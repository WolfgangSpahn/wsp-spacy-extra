import sys
import logging
from rich.table import Table

from spacy.tokens import Doc, Token

# from rpds import List
# from typing_extensions import Doc

if __name__ == "__main__":
    # setup rich logging for standalone testing
    if logging.getLogger().handlers != []:
        print("WEIRD: We should be alone in this logger, but found handlers:", logging.getLogger().handlers)
        sys.exit()
    from rich.console import Console
    from rich.logging import RichHandler
    console = Console()
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console)],
    )

logger = logging.getLogger(__name__)

from spacy.tokens import Token

from spacyExtra.utils import (
    get_verb_chain,
    subjects,
    objects,
    indirect_objects,
    prepositional_objects
)

def collect_from_chain(chain, fn):
    """
    Collect arguments from all verbs in a chain.
    """
    logger.info(f"collect from chain: {[v.text for v in chain]} with function {fn.__name__}")

    results = []

    for v in chain:
        results.extend(fn(v))

        for c in v.children:
            if c.dep_ == "conj" and c.pos_ == "VERB":
                results.extend(fn(c))

    return results

def predicate_frame(root: Token) -> dict:
    """
    Build a semantic frame from the clause rooted at `root`.

    Output example:
        predicate: allow
        ARG0: John and Mary
        ARG1: the old house in London
        ARG2: me
        PP:  in December
    """
    logger.info(f"Building frame for root verb: '{root.text}' (lemma: '{root.lemma_}')")
    frame = {}

    chain = get_verb_chain(root)
    lexical = chain[-1]

    frame["predicate"] = lexical.lemma_

    frame["controls"] = [v.text for v in chain[:-1]] if len(chain) > 1 else []

    # ARG0 – subject
    
    subs = subjects(root)

    if subs:
        frame["ARG0"] = subs

    # ARG1 – direct object
    objs = objects(root, extended=True)
    if objs:
        frame["ARG1"] = objs

    # ARG2 – indirect object
    iobjs = indirect_objects(root, extended=True)
    if iobjs:
        frame["ARG2"] = iobjs

    # PP arguments
    pps = prepositional_objects(root, extended=True)
    if pps:
        frame["PP"] = pps

    return frame

def predicate_roots(doc: Doc) -> list[Token]:
    """
    Return predicate roots for the sentence.

    - If no verb coordination → return the root verb
    - If root verb has coordinated verbs → return all of them
    """

    root = next(t for t in doc if t.head == t)

    if root.pos_ != "VERB":
        return []

    preds = [root]

    for child in root.children:
        if child.dep_ == "conj" and child.pos_ == "VERB":
            preds.append(child)
    logger.info(f"Predicate roots found: {[p.text for p in preds]}")
    return preds

def predicate_frames(doc: Doc) -> list[dict]:
    """
    Extract frames for all predicates in a sentence.
    """

    frames = []
    index = {}

    for verb in predicate_roots(doc):

        chain = get_verb_chain(verb)
        lexical = chain[0]

        frame = predicate_frame(lexical)
        frame["controls"] = [v.text for v in chain[:-1]]

        frames.append(frame)
        index[lexical.i] = frame

    # --- coordination argument sharing ---
    for verb in predicate_roots(doc):

        if verb.dep_ != "conj":
            continue

        head = verb.head
        if head.i not in index or verb.i not in index:
            continue

        f1 = index[head.i]
        f2 = index[verb.i]

        for role in ["ARG0", "ARG1", "ARG2"]:

            a = f1.get(role, [])
            b = f2.get(role, [])

            merged = list({*a, *b})

            if merged:
                f1[role] = merged
                f2[role] = merged

        # PP handling
        p1 = f1.get("PP", [])
        p2 = f2.get("PP", [])

        merged = list({*p1, *p2})

        if merged:
            f1["PP"] = merged
            f2["PP"] = merged

    return frames



def print_frame(frame: dict):

    print("predicate:", frame["predicate"])
    print("controls:", frame["controls"])   

    for role in ["ARG0", "ARG1", "ARG2", "PP"]:
        if role in frame:
            print(f"{role}:", frame[role])


def print_rich_frame(console, frame: dict):

    table = Table(title="Predicate Frame", show_header=True, header_style="bold magenta")

    table.add_column("Role", style="cyan", width=10)
    table.add_column("Value", style="white")

    table.add_row("predicate", str(frame["predicate"]))
    table.add_row("controls", ", ".join(frame.get("controls", [])))

    for role in ["ARG0", "ARG1", "ARG2", "PP"]:
        if role in frame and frame[role]:
            value = ", ".join(str(v) for v in frame[role])
            table.add_row(role, value)

    console.print(table)

def print_frames(console: Console, doc: Doc):
    for frame in predicate_frames(doc):
        print_rich_frame(console, frame)

if __name__ == "__main__":
    import spacy
    import spacyExtra.utils as su

    from spacyExtra.pretty import pretty

    logger.debug("Running smoke test for spacyExtra.utils")

    nlp = spacy.load("en_core_web_lg")

    examples = [
        "John and Mary do not need at all to allow me to buy in December the old house in London.",
        "John bought and renovated the house in London."
    ]

    for example in examples:
        doc = nlp(example)
        pretty(console, doc)
        print("Original text:", doc.text)

        print_frames(console, doc)
        print("-" * 60)


