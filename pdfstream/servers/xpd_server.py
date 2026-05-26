"""The analysis server. Process raw image to PDF.

Uses tiled's streaming API for input — no ZMQ proxy needed between data collection
and this server. Subscribes to the tiled catalog for new runs, then subscribes to
each run's primary stream datasets for live processing.

Optionally publishes analyzed results via ZMQ for downstream servers (save, vis).
"""
import copy
import datetime
import signal
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from tiled.client import from_uri

import pdfstream
import pdfstream.callbacks.from_descriptor as from_desc
import pdfstream.callbacks.from_start as from_start
import pdfstream.io as io
from pdfstream.callbacks.analysis import (
    AnalysisConfig, VisConfig, ExportConfig, Exporter, Visualizer, process
)
from pdfstream.callbacks.calibration import CalibrationConfig
from pdfstream.callbacks.filling import TiledStreamHandler
from pdfstream.errors import ValueNotFoundError
from pdfstream.vend.formatters import SpecialStr


class XPDConfig(CalibrationConfig, AnalysisConfig, VisConfig, ExportConfig):
    """The configuration for the xpd data reduction."""

    def __init__(self, *args, **kwargs):
        super(XPDConfig, self).__init__(*args, **kwargs)
        self.add_section("FUNCTIONALITY")
        self.add_section("PUBLISH TO")

    @property
    def functionality(self) -> dict:
        return {
            "do_calibration": self.getboolean("FUNCTIONALITY", "do_calibration", fallback=True),
            "dump_to_db": self.getboolean("FUNCTIONALITY", "dump_to_db", fallback=True),
            "export_files": self.getboolean("FUNCTIONALITY", "export_files", fallback=True),
            "visualize_data": self.getboolean("FUNCTIONALITY", "visualize_data", fallback=True),
            "send_messages": self.getboolean("FUNCTIONALITY", "send_messages", fallback=False),
        }

    @property
    def an_db(self) -> str:
        return self.get("DATABASE", "an_db", fallback="")

    @property
    def publish_host(self) -> str:
        return self.get("PUBLISH TO", "host", fallback="")

    @property
    def publish_port(self) -> int:
        return self.getint("PUBLISH TO", "port", fallback=5567)

    @property
    def publish_prefix(self) -> bytes:
        return self.get("PUBLISH TO", "prefix", fallback="an").encode()


class XPDServerConfig(XPDConfig):
    """The configuration for xpd server."""

    def read(self, filenames, encoding=None):
        returned = super(XPDServerConfig, self).read(filenames, encoding=encoding)
        if not returned:
            raise FileNotFoundError("No such configuration file {}".format(filenames))
        return returned


class XPDServer:
    """The XPD analysis server. Watches a tiled catalog for new runs and processes them.

    Uses tiled's ``subscribe()`` / ``child_created`` streaming API to detect new runs,
    then subscribes to each run's primary stream datasets for live image processing.
    Publishes analyzed results via ZMQ for downstream save/vis servers.
    """

    def __init__(self, config: XPDServerConfig):
        self.config = config
        self.functionality = config.functionality

        # Connect to tiled raw database
        raw_db = config.raw_db
        raw_db_api_key = config.raw_db_api_key
        raw_kwargs = {"uri": raw_db}
        if raw_db_api_key:
            raw_kwargs["api_key"] = raw_db_api_key
        self.tiled_client = from_uri(**raw_kwargs) if raw_db else None

        # Output writers
        self._an_client = None
        if self.functionality["dump_to_db"] and config.an_db:
            an_kwargs = {"uri": config.an_db}
            self._an_client = from_uri(**an_kwargs)

        # ZMQ Publisher for analyzed data (downstream save/vis servers)
        self._publisher = None
        if self.functionality.get("send_messages") and config.publish_host:
            from bluesky.callbacks.zmq import Publisher
            address = (config.publish_host, config.publish_port)
            self._publisher = Publisher(address, prefix=config.publish_prefix)
            io.server_message(f"XPDServer: publishing analyzed data to "
                              f"{config.publish_host}:{config.publish_port} "
                              f"prefix={config.publish_prefix}")

        self._catalog_sub = None
        self._stop_event = threading.Event()
        self._known_uids = set()

    def start(self):
        """Start watching the tiled catalog for new runs."""
        if not self.tiled_client:
            io.server_message("XPDServer: ERROR - no tiled client configured (raw_db)")
            return

        io.server_message(f"XPDServer: subscribing to catalog at '{self.config.raw_db}'")
        # Record existing run UIDs so we skip them when the subscription replays
        self._known_uids = set(self.tiled_client.keys())
        io.server_message(f"XPDServer: {len(self._known_uids)} existing run(s) will be skipped")
        self._catalog_sub = self.tiled_client.subscribe()
        self._catalog_sub.child_created.add_callback(self._on_new_run)
        self._catalog_sub.start_in_thread(0)
        io.server_message("XPDServer: listening for new runs. Press Ctrl+C to stop.")

        # Block until stopped
        try:
            self._stop_event.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self):
        """Stop all subscriptions and clean up."""
        io.server_message("XPDServer: shutting down...")
        self._stop_event.set()
        if self._catalog_sub:
            self._catalog_sub.disconnect()
            self._catalog_sub = None
        io.server_message("XPDServer: shutdown complete.")

    def _on_new_run(self, update):
        """Called when a new run appears in the tiled catalog."""
        run = update.child()
        metadata = run.metadata
        start_doc = metadata.get("start", {})
        uid = start_doc.get("uid", "unknown")

        # Skip runs that already existed when we started
        if uid in self._known_uids:
            return
        self._known_uids.add(uid)

        io.server_message(f"XPDServer: new run detected: '{uid}'")

        # Skip dark frames
        if start_doc.get(self.config.dark_identifier):
            io.server_message("Receive a dark frame run. Ignore it.")
            return

        # Skip calibration runs (for now — could be extended)
        if start_doc.get(self.config.calib_identifier):
            io.server_message("Receive a calibration run. Skipping (not yet supported in streaming mode).")
            return

        # Process measurement run in a background thread
        thread = threading.Thread(
            target=self._handle_run, args=(run, start_doc),
            daemon=True, name=f"run-{uid[:8]}"
        )
        thread.start()

    def _handle_run(self, run, start_doc):
        """Handle a single measurement run: set up config, subscribe to streams, process."""
        uid = start_doc.get("uid", "unknown")
        io.server_message(f"Processing run '{uid}'")

        # Set up analysis config
        config = copy.deepcopy(self.config)
        config.read_user_config(start_doc.get("user_config", {}))

        # Extract calibration metadata
        ai = None
        try:
            ai = from_start.query_ai(start_doc, calibration_md_key=config.calibration_md_key)
            io.server_message("Read the calibration data in the start.")
        except ValueNotFoundError as error:
            io.server_message(f"Failed to find calibration data: {error}")

        # Extract PDF transform info
        bt_info = {}
        try:
            bt_info = from_start.query_bt_info(
                start_doc,
                composition_key=config.composition_key,
                wavelength_key=config.wavelength_key,
                default_composition="Ni"
            )
        except ValueNotFoundError as error:
            io.server_message(f"Encounter error when searching the metadata: {error}")

        # Set up output directory and file prefix
        new_start = dict(**start_doc, an_config=config.to_dict(), pdfstream_version=pdfstream.__version__)
        new_start["readable_time"] = datetime.datetime.fromtimestamp(
            start_doc.get("time", time.time())
        ).strftime("%Y%m%d-%H%M%S")
        new_start.setdefault("sample_name", "unnamed_sample")
        new_start.setdefault("original_run_uid", uid)

        d = config.directory
        fp = config.file_prefix
        dirc = Path(str(Path(d).expanduser().joinpath(new_start["sample_name"])).format(start=start_doc))
        if config.save_file:
            dirc.mkdir(parents=True, exist_ok=True)
        file_prefix = SpecialStr(fp).format(start=new_start)

        # Get independent variables for filename generation
        indeps = from_start.get_indeps(start_doc, exclude={"time"})

        # Publish start document for downstream servers
        an_run_uid = str(uuid.uuid4())
        new_start["uid"] = an_run_uid
        descriptor_uid = str(uuid.uuid4())
        descriptor_emitted = [False]

        if self._publisher:
            self._publisher("start", new_start)

        dark_state = {"image": None}
        dark_checked = [False]
        handler_ref = {"handler": None}

        # Create image processing callback
        def on_image(image: np.ndarray, scalar_data: dict, seq_num: int):
            io.server_message(f"Processing frame {seq_num}, shape={image.shape}")

            if not dark_checked[0]:
                dark_checked[0] = True
                image_key = handler_ref["handler"].image_key if handler_ref["handler"] else None
                if image_key:
                    try:
                        dark_state["image"] = from_start.query_dk_img(
                            start_doc,
                            db=self.tiled_client,
                            dk_id_key=config.dk_id_key,
                            det_name=image_key,
                        )
                        io.server_message(
                            f"Read dark image for detector '{image_key}', "
                            f"shape={np.asarray(dark_state['image']).shape}"
                        )
                    except ValueNotFoundError as error:
                        io.server_message(f"Failed to find the dark: {error}")

            # Get units for independent variables from scalar data keys
            indep2unit = {k: "" for k in indeps if k in scalar_data}

            # Build filename
            indep_str = from_desc.get_indep_str(scalar_data, indep2unit)
            filename = file_prefix + indep_str + "{:04d}".format(seq_num)
            directory = str(dirc)
            if not config.save_file:
                filename, directory = None, None

            # Run the processing pipeline
            an_data = process(
                raw_img=image,
                ai=ai,
                user_mask=config.user_mask,
                auto_mask=config.auto_mask,
                dk_img=dark_state["image"],
                integ_setting=config.integ_setting,
                mask_setting=config.mask_setting,
                pdfgetx_setting=dict(**bt_info, **config.trans_setting),
                filename=filename,
                directory=directory,
                pdfgetx=config.pdfgetx
            )

            # Filter if needed
            valid_keys = config.valid_keys
            if valid_keys:
                an_data = {k: v for k, v in an_data.items() if k in valid_keys}

            # Publish analyzed data as documents for downstream servers
            if self._publisher:
                # Emit descriptor on first event
                if not descriptor_emitted[0]:
                    data_keys = {}
                    for k, v in an_data.items():
                        arr = np.asarray(v)
                        data_keys[k] = {
                            "dtype": "array" if arr.ndim > 0 else "number",
                            "shape": list(arr.shape),
                            "source": "pdfstream",
                        }
                    desc_doc = {
                        "uid": descriptor_uid,
                        "run_start": an_run_uid,
                        "time": time.time(),
                        "data_keys": data_keys,
                        "name": "primary",
                        "configuration": {},
                        "object_keys": {},
                        "hints": {"fields": ["chi_max", "chi_argmax", "gr_max", "gr_argmax"]},
                    }
                    self._publisher("descriptor", desc_doc)
                    descriptor_emitted[0] = True

                # Emit event
                event_doc = {
                    "uid": str(uuid.uuid4()),
                    "descriptor": descriptor_uid,
                    "seq_num": seq_num,
                    "time": time.time(),
                    "data": an_data,
                    "timestamps": {k: time.time() for k in an_data},
                    "filled": {k: True for k in an_data},
                }
                self._publisher("event", event_doc)

            io.server_message(f"Finished processing frame {seq_num}")

        # Read and process all frames from the run (blocks until done)
        num_points = start_doc.get("num_points", None)
        frames_processed = [0]

        def on_complete():
            """Called after all frames are processed."""
            if self._publisher:
                stop_doc = {
                    "uid": str(uuid.uuid4()),
                    "run_start": an_run_uid,
                    "time": time.time(),
                    "exit_status": "success",
                    "num_events": {"primary": frames_processed[0]},
                }
                self._publisher("stop", stop_doc)
            io.server_message(f"Run '{uid}': complete ({frames_processed[0]} frames)")

        # Wrap on_image to track frame count
        def on_image_wrapper(image, scalar_data, seq_num):
            on_image(image, scalar_data, seq_num)
            frames_processed[0] = seq_num

        handler = TiledStreamHandler(
            run, on_image=on_image_wrapper, on_complete=on_complete,
            num_points=num_points, stream_name="primary"
        )
        handler_ref["handler"] = handler
        handler.start()

        io.server_message(f"Run '{uid}': done, image_key='{handler.image_key}'")


def make_and_run(
    cfg_file: str = None,
    *,
    suppress_warning: bool = True,
):
    """Run the xpd data reduction server.

    Parameters
    ----------
    cfg_file :
        The path to configuration .ini file.

    suppress_warning :
        If True, all warning will be suppressed.
    """
    if suppress_warning:
        import warnings
        warnings.simplefilter("ignore")
    config = XPDServerConfig()
    config.read(cfg_file)
    server = XPDServer(config)

    def handle_signal(sig, frame):
        server.shutdown()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    server.start()
