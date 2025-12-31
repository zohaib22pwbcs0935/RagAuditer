import logging

def setup_logger():
    # Log file ka naam
    log_file = "app_debug.log"
    
    # Format: Time - File Name - Level - Message
    log_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # File Handler: Logs ko file mein save karne ke liye
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(log_format)

    # Console Handler: Logs ko terminal (black screen) par dikhane ke liye
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)

    # Main Logger config
    logger = logging.getLogger("ChatbotSystem")
    logger.setLevel(logging.INFO)
    
    # Handlers add karna
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger

# Globally available logger instance
custom_logger = setup_logger()