"""Shared label set: Ekman's six basic emotions plus neutral.

GoEmotions (28 fine-grained labels) is mapped onto this set with the
official Ekman mapping. DailyDialog already uses the same seven classes.
"""

LABELS = ["neutral", "anger", "disgust", "fear", "joy", "sadness", "surprise"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for i, name in enumerate(LABELS)}

# DailyDialog emotion ids -> our label names
DAILYDIALOG_ID2LABEL = {
    0: "neutral",  # "no emotion"
    1: "anger",
    2: "disgust",
    3: "fear",
    4: "joy",      # "happiness"
    5: "sadness",
    6: "surprise",
}
