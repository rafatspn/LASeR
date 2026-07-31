import logging
from datetime import datetime
from pathlib import Path


LOGGER_NAME = "laser"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logger(log_file: str, log_level: int = logging.INFO) -> logging.Logger:
    """Configure and return the framework logger."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(log_level)
    logger.propagate = False

    # Reconfiguration is useful in tests and prevents duplicate log entries.
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()

    formatter = logging.Formatter(LOG_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    while True:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_log_path = log_path.with_name(
            f"{log_path.stem}_{timestamp}{log_path.suffix}"
        )
        try:
            file_handler = logging.FileHandler(
                run_log_path,
                mode="x",
                encoding="utf-8",
            )
            break
        except FileExistsError:
            continue

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.info("event=logger_configured log_file=%s", run_log_path)
    return logger
