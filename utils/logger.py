# =========================================================
# File: utils/logger.py
# Project: customer_lifetime_value_forecaster
# =========================================================

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent

LOG_DIR = (

    PROJECT_ROOT
    / "logs"
)

LOG_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Log File Configuration
# =========================================================

CURRENT_DATE = datetime.now().strftime(

    "%Y_%m_%d"
)

LOG_FILE = (

    LOG_DIR
    / f"clv_forecaster_{CURRENT_DATE}.log"
)


# =========================================================
# Logger Configuration
# =========================================================

LOGGER_NAME = (

    "CustomerLifetimeValueLogger"
)

LOG_LEVEL = logging.INFO

LOG_FORMAT = (

    "%(asctime)s | "
    "%(levelname)s | "
    "%(filename)s | "
    "%(funcName)s | "
    "Line %(lineno)d | "
    "%(message)s"
)

DATE_FORMAT = (

    "%Y-%m-%d %H:%M:%S"
)


# =========================================================
# Create Logger
# =========================================================

logger = logging.getLogger(

    LOGGER_NAME
)

logger.setLevel(

    LOG_LEVEL
)


# =========================================================
# Prevent Duplicate Logs
# =========================================================

if not logger.handlers:

    # =====================================================
    # File Handler
    # =====================================================

    file_handler = RotatingFileHandler(

        LOG_FILE,

        maxBytes=5 * 1024 * 1024,

        backupCount=5
    )

    file_handler.setLevel(

        LOG_LEVEL
    )

    # =====================================================
    # Console Handler
    # =====================================================

    console_handler = logging.StreamHandler()

    console_handler.setLevel(

        LOG_LEVEL
    )

    # =====================================================
    # Formatter
    # =====================================================

    formatter = logging.Formatter(

        fmt=LOG_FORMAT,

        datefmt=DATE_FORMAT
    )

    file_handler.setFormatter(

        formatter
    )

    console_handler.setFormatter(

        formatter
    )

    # =====================================================
    # Add Handlers
    # =====================================================

    logger.addHandler(

        file_handler
    )

    logger.addHandler(

        console_handler
    )


# =========================================================
# Logging Utility Functions
# =========================================================

def log_info(message: str):
    """
    Log INFO level messages.
    """

    logger.info(

        message
    )


def log_warning(message: str):
    """
    Log WARNING level messages.
    """

    logger.warning(

        message
    )


def log_error(message: str):
    """
    Log ERROR level messages.
    """

    logger.error(

        message
    )


def log_critical(message: str):
    """
    Log CRITICAL level messages.
    """

    logger.critical(

        message
    )


def log_debug(message: str):
    """
    Log DEBUG level messages.
    """

    logger.debug(

        message
    )


# =========================================================
# Example Logging Usage
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print(" Testing Logger Module ")
    print("========================================")

    log_info(

        "Logger initialized successfully."
    )

    log_warning(

        "This is a warning message."
    )

    log_error(

        "This is an error message."
    )

    log_debug(

        "This is a debug message."
    )

    log_critical(

        "This is a critical message."
    )

    print(f"\nLog File Created:")
    print(LOG_FILE)

    print("\n========================================")
    print(" Logger Test Completed ")
    print("========================================")
