import spacy


def main():
    nlp = spacy.load("en_core_web_sm")

    text = (
        "Rahul Sharma and Amit Kumar live in Delhi. "
        "Rahul purchased a Wireless Mouse for INR 799. "
        "His email is rahul@example.com. "
        "His order ID is ORD-1002."
    )

    doc = nlp(text)

    print("\n--- Pipeline components ---")
    print(nlp.pipe_names)

    print("\n--- Tokens ---")

    for token in doc:
        print(
            token.text,
            token.pos_,
            token.lemma_
        )

    print("\n--- Named entities ---")

    for entity in doc.ents:
        print({
            "text": entity.text,
            "label": entity.label_,
            "start": entity.start_char,
            "end": entity.end_char
        })

    
    print("\n--- Anonymized text ---")

    print(anonymize_names(text, nlp))


def anonymize_names(text, nlp):
    doc = nlp(text)

    entities = [
        entity
        for entity in doc.ents
        if entity.label_ in ("PERSON", "GPE")
    ]

    anonymized = text

    for entity in reversed(entities):
        anonymized = (
            anonymized[:entity.start_char]
            + f"<{entity.label_}>"
            + anonymized[entity.end_char:]
        )

    return anonymized


if __name__ == "__main__":
    main()