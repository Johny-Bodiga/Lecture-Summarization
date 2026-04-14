from transformers import pipeline

class BartSummarizer:

    def __init__(self):
        self.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=0
        )

    def summarize(self, text):

        max_chunk = 900
        text_chunks = []

        while len(text) > max_chunk:
            split = text[:max_chunk].rfind(".")
            if split == -1:
                split = max_chunk
            text_chunks.append(text[:split])
            text = text[split:]

        text_chunks.append(text)

        summaries = []

        for chunk in text_chunks:
            summary = self.summarizer(
                chunk,
                max_length=120,
                min_length=30,
                do_sample=False
            )[0]["summary_text"]

            summaries.append(summary)

        return " ".join(summaries)