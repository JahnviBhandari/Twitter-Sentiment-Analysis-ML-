import re

def clean_text(text):

    text = text.lower()

    # remove urls
    text = re.sub(
        r'http\S+|www\S+',
        '',
        text
    )

    # remove mentions
    text = re.sub(
        r'@\w+',
        '',
        text
    )

    # remove hashtags symbol
    text = re.sub(
        r'#',
        '',
        text
    )

    # remove special characters
    text = re.sub(
        r'[^a-zA-Z\s]',
        '',
        text
    )

    return text