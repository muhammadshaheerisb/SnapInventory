"""Student module (TODOs 1-2): loads the pretrained object detector and runs it on a photo."""
from vision import load_model


def initialize_detector():
    detector = load_model()
    return detector


def detect_objects(model, photo):
    predictions = model.predict(photo)
    return predictions
