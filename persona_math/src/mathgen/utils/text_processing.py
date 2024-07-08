from langdetect import detect

def filter_language(texts, languages=["en", "de"]):
    return [text for text in texts if detect(text) in languages]