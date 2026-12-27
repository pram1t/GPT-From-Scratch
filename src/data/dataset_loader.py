from itertools import islice
from datasets import load_dataset
from collections.abc import Iterator #this is just a time annotation not something we can use as a generator



def load_texts(max_documents: int, dataset_name, dataset_config, split, streaming) -> Iterator[str]:
    dataset = load_dataset(
        dataset_name,
        name=dataset_config,
        split=split,
        streaming=streaming)

    for i in islice(dataset, max_documents):# islice() limits the number of records
        text = i.get("text", "")# .get() safely handles a missing text field

        if isinstance(text, str) and text.strip(): # .strip() filters whitespace-only documents
            #texts.append(text)# this is a memory bottleneck so as calling it each tome retuned the entire dataset
            #so we convert this into a generator function and now each call only return its next string of text
            yield text
