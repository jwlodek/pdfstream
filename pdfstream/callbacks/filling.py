"""Read data from a tiled run's stream and dispatch frames to a processor."""
import time

import numpy as np

from pdfstream.io import server_message


class TiledStreamHandler:
    """Read image data from a tiled run's stream and process each frame.

    Reads data directly from the tiled dataset (synchronous). Designed to be
    called from a background thread. Waits for the stream to become available,
    identifies the 2D image key from stream metadata, reads all frames, and
    calls ``on_image`` for each one.

    Parameters
    ----------
    run :
        A tiled run client (already resolved, e.g. ``tiled_client[uid]``).
    on_image :
        Callback function called for each image frame. Signature:
        ``on_image(image: np.ndarray, scalar_data: dict, seq_num: int)``
    on_complete :
        Optional callback called after all frames have been processed.
    num_points :
        Expected number of frames. Used to wait for all data before reading.
    stream_name :
        The stream name to read from. Default is "primary".
    poll_interval :
        Seconds to wait between checks when waiting for data. Default 1.0.
    timeout :
        Maximum seconds to wait for the stream/data to appear. Default 30.
    """

    def __init__(self, run, on_image, on_complete=None, num_points=None,
                 stream_name="primary", poll_interval=1.0, timeout=30):
        self.run = run
        self.on_image = on_image
        self.on_complete = on_complete
        self._num_points = num_points
        self.stream_name = stream_name
        self._poll_interval = poll_interval
        self._timeout = timeout
        self._image_key = None
        self._scalar_keys = []
        self._seq_num = 0

    def start(self):
        """Wait for the stream, read data, and process all frames.

        This method blocks until all frames are processed or timeout is reached.
        Call from a background thread.
        """
        stream = self._wait_for_stream()
        if stream is None:
            return

        self._discover_keys(stream)
        if not self._image_key:
            server_message("TiledStreamHandler: no image key found, nothing to process")
            return

        self._read_and_process(stream)

        if self.on_complete:
            self.on_complete()

    def _wait_for_stream(self):
        """Wait for the run's stream to be available. Returns stream or None on timeout."""
        deadline = time.time() + self._timeout
        while time.time() < deadline:
            try:
                stream = self.run[self.stream_name]
                if stream is not None:
                    return stream
            except (KeyError, TypeError):
                pass
            time.sleep(self._poll_interval)
        server_message(f"TiledStreamHandler: timeout waiting for stream '{self.stream_name}'")
        return None

    def _discover_keys(self, stream):
        """Identify image vs scalar keys from the stream metadata."""
        meta = dict(stream.metadata)
        data_keys = set(meta.get("data_keys", {}).keys())
        if not data_keys:
            data_keys = set(stream.keys())

        for key in data_keys:
            try:
                dataset = stream[key]
                shape = dataset.structure().shape
                if len(shape) >= 2 and self._image_key is None:
                    self._image_key = key
                else:
                    self._scalar_keys.append(key)
            except (KeyError, TypeError):
                pass

        server_message(f"TiledStreamHandler: image key = '{self._image_key}', "
                       f"scalar keys = {self._scalar_keys}")

    def _read_and_process(self, stream):
        """Read all image frames from the stream and process them."""
        dataset = stream[self._image_key]

        # Wait for expected data to be written
        expected = self._num_points or 1
        deadline = time.time() + self._timeout
        while time.time() < deadline:
            shape = dataset.structure().shape
            if shape[0] >= expected:
                break
            time.sleep(self._poll_interval)

        # Read all image data at once
        images = np.asarray(dataset.read())
        server_message(f"TiledStreamHandler: read {len(images)} frame(s) from '{self._image_key}'")

        # Read scalar data if available
        scalar_data = {}
        for key in self._scalar_keys:
            try:
                scalar_data[key] = np.asarray(stream[key].read())
            except (KeyError, TypeError):
                pass

        # Process each frame
        for i in range(len(images)):
            self._seq_num = i + 1
            image = images[i]
            # Squeeze to 2D (e.g. (1, H, W) -> (H, W))
            while image.ndim > 2:
                image = image.squeeze(axis=0)

            # Get scalar values for this frame
            frame_scalars = {}
            for key, arr in scalar_data.items():
                if i < len(arr):
                    frame_scalars[key] = arr[i]

            server_message(f"TiledStreamHandler: processing frame {self._seq_num}, "
                           f"shape={image.shape}")
            self.on_image(image, frame_scalars, self._seq_num)

        server_message(f"TiledStreamHandler: all {self._seq_num} frame(s) processed")

    @property
    def image_key(self):
        return self._image_key

    def stop(self):
        """No-op for compatibility. Synchronous handler has nothing to disconnect."""
        pass
