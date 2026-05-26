import typing as tp

from bluesky_tiled_plugins import BlueskyRun
from tiled.client import from_uri

from pdfstream.analyzers.base import AnalyzerConfig, Analyzer
from pdfstream.servers.xpd_server import XPDConfig


class XPDAnalyzerConfig(XPDConfig, AnalyzerConfig):
    """The configuration of the XPDAnalyzer."""
    pass


class XPDAnalyzer(Analyzer):
    """The class to process the XPD data to PDF data."""

    def __init__(self, config: XPDAnalyzerConfig):
        super().__init__()
        self.config = config


def replay(run) -> tp.Tuple[XPDAnalyzerConfig, XPDAnalyzer]:
    """Generate the original data, original configure and the XPD analyzer of it.

    Parameters
    ----------
    run :
        The run containing the processed data.

    Returns
    -------
    config :
        The original configuration.

    analyzer :
        The original analyzer.
    """
    config = XPDAnalyzerConfig()
    config.read_run(run)
    analyzer = XPDAnalyzer(config)
    return config, analyzer


def retrieve_original_run(run: BlueskyRun) -> tp.Union[None, tp.Any]:
    """Retrieve the original run."""
    start = run.metadata['start']
    if 'original_run_uid' not in start:
        raise Warning("Missing original_run_uid. Cannot retrieve original run.")
    if 'original_db' not in start:
        raise Warning("Missing original_db. Cannot retrieve original run.")
    try:
        db = from_uri(start['original_db'])
    except Exception:
        raise Warning("Cannot connect to {}. Cannot retrieve original run.".format(start['original_db']))
    try:
        return db[start['original_run_uid']]
    except KeyError:
        raise Warning("Run {} not found in database.".format(start['original_run_uid']))
