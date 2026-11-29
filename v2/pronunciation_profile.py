"""Small, versioned inference pronunciation profile; never edits written text."""
import re

VERSION = 'noun-conserto-closed-e-r01'
# Only explicit singular noun phrases. A bare word or a verb context is left alone.
PATTERN = re.compile(r'(?P<context>\b(?:o|um|do|no|pelo|ao)\s+)(?P<word>conserto)\b', re.IGNORECASE)


def prepare(text):
    applied = []
    def replace(match):
        word = match['word']
        hint = word[:4] + ('Ê' if word[4].isupper() else 'ê') + word[5:]
        applied.append({'rule':VERSION, 'written':word, 'hint':hint,
                        'source_span':list(match.span('word'))})
        return match['context'] + hint
    return PATTERN.sub(replace, text), applied
