import logging
from rich.logging import RichHandler
from rich import console

def setup_logger(console, name="wsd_system", log_file="wsd_debug.log", level=logging.INFO):
    """
    Set up logging with both console and file output.
    
    Args:
        name: Logger name
        log_file: Path to log file
        level: Logging level
    
    Returns:
        Configured logger instance
    """
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Prevent propagation to parent/root loggers to avoid duplicate messages
    # logger.propagate = False
    
    # Clear existing handlers to avoid duplicates
    logger.handlers = []
    
    # Console handler with Rich
    console_handler = RichHandler(console=console)
    console_handler.setLevel(level)
    
    logger.addHandler(console_handler)

    
    # Silence HTTP debug logs from transformers/huggingface
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    
   
    return logger

# Get a rich console instance
console = console.Console()

# Create default logger instance
