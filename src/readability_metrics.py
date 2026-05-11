import textstat

class TraditionalReadability:

    def compute(self, text):
        return {
            "flesch_reading_ease": textstat.flesch_reading_ease(text),
            "flesch_grade": textstat.flesch_kincaid_grade(text),
            "gunning_fog": textstat.gunning_fog(text),
            "dale_chall": textstat.dale_chall_readability_score(text)
        }