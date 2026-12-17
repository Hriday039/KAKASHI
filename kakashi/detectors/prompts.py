"""Fixed prompt templates (Sec. 4.2): three paraphrases for decoders and three
hypothesis wordings for NLI encoders. Template 0 is the primary one."""

DECODER_TEMPLATES = [
    "You are a security analyst. Classify the following log line.\n"
    "Log: {line}\n"
    "Is this log line normal or an attack/anomaly? Reply with one word: normal or anomaly.\nAnswer:",
    "Below is one event from a system or network log.\n"
    "Event: {line}\n"
    "Question: does this event indicate an attack or a system anomaly, or is it normal operation? "
    "Respond with exactly one word, either 'anomaly' or 'normal'.\nAnswer:",
    "Log entry: {line}\n"
    "Label this log entry as 'normal' or 'anomaly' (anomaly = malicious activity or failure).\nAnswer:",
]
POS_WORDS = ["anomaly", "attack", "Anomaly", "Attack", "anom"]
NEG_WORDS = ["normal", "Normal", "norm"]

# NLI: (positive hypothesis, negative hypothesis). Template 0 = original Kakashi-v0 labels.
NLI_LABELS = [
    ("malicious cyber attack or failure", "normal network traffic"),
    ("an attack or system anomaly", "normal operation"),
    ("something is wrong", "everything is normal"),
]
NLI_HYPOTHESIS = "This log line describes {}."
