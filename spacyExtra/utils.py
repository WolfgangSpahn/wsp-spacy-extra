"""
spacyExtra/utils.py

Higher-level spaCy utilities for clause extraction,
semantic frames, and syntactic analysis.
"""
import sys
import logging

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

import sys
from typing import List, Iterable, Optional
from spacy.tokens import Token, Span, Doc


# ============================================================
# ROOT
# ============================================================

def get_root(doc: Doc) -> Token:
    """
    Return root token.
    """
    for t in doc:
        if t.head == t:
            return t
    raise ValueError("Root not found")

# ============================================================
# TEXT
# ============================================================

def head_text(token: Token) -> str:
    """
    Return text of token and all text in its subtree.
    """
    return " ".join(t.text for t in token.subtree)

# ============================================================
# SPANS
# ============================================================

def subtree_span(token: Token) -> Span:
    """
    Return span covering token and its subtree.
    """
    return token.doc[token.left_edge.i: token.right_edge.i + 1]


def tokens_to_span(tokens: Iterable[Token]) -> Span:
    """
    Convert a list of tokens to a span covering those tokens.
    """
    tokens = sorted(tokens, key=lambda t: t.i)
    return tokens[0].doc[tokens[0].i: tokens[-1].i + 1]


# ============================================================
# COORDINATION
# ============================================================

def expand_coordination(token: Token) -> List[Token]:
    """
    Return token + coordinated tokens.

    Example:
    John and Mary → [John, Mary]
    """
    tokens = [token]

    for child in token.children:
        if child.dep_ == "conj":
            tokens.append(child)

    return sorted(tokens, key=lambda t: t.i)


# ============================================================
# NOUN PHRASES
# ============================================================

def noun_phrase(token: Token) -> Span:
    """
    Return noun phrase span for a given token.
    """
    return subtree_span(token)


def noun_phrase_head(token: Token) -> Token:
    """
    Return syntactic head of NP.
    """
    if token.dep_ == "compound":
        return token.head
    return token


def noun_phrase_no_det(token: Token) -> Span:
    """
    Return noun phrase span without determiners.
    """
    tokens = [t for t in token.subtree if t.dep_ != "det"]
    return tokens_to_span(tokens)


def normalize_noun_phrase(token: Token) -> str:
    """
    Normalize NP for semantic frames.
    """
    tokens = [
        t.lemma_.lower()
        for t in token.subtree
        if t.dep_ not in {"det", "punct"}
    ]
    return " ".join(tokens)


# ============================================================
# COMPOUND NOUNS
# ============================================================

def compound_noun(token: Token) -> List[Token]:
    """
    Return list of tokens in compound noun, including the head token.

    Example:
     "New York City" → [New, York, City]
    """
    compounds = [c for c in token.children if c.dep_ == "compound"]
    parts = compounds + [token]
    return sorted(parts, key=lambda t: t.i)


def compound_text(token: Token) -> str:
    """
    Return text of compound noun, including the head token.

    Example:
     "New York City" → "New York City"
    """
    return " ".join(t.text for t in compound_noun(token))


# ============================================================
# SUBJECTS / OBJECTS
# ============================================================

SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj"}
OBJECT_DEPS = {"dobj", "obj"}
IOBJECT_DEPS = {"iobj", "dative"}


def subjects(verb: Token) -> List[Span]:
    """
    Return subject spans for a verb.

    Handles coordinated subjects like:
        John and Mary → "John and Mary"
    """

    spans: List[Span] = []

    for child in verb.children:

        if child.dep_ in SUBJECT_DEPS:

            # if this subject is part of coordination,
            # only return the coordination head
            if child.dep_ == "conj":
                continue

            spans.append(subtree_span(child))

    return spans

def objects(verb: Token, extended: bool = False) -> List[Span]:
    """
    Return direct object spans.

    Handles parser mistake where pronoun dobj is actually indirect object.
    """

    verbs = get_verb_chain(verb) if extended else [verb]

    obj_heads = []

    for v in verbs:
        dobjs = [c for c in v.children if c.dep_ in OBJECT_DEPS]

        # repair: pronoun dobj + noun dobj → pronoun is indirect
        if len(dobjs) > 1:
            dobjs = [o for o in dobjs if o.pos_ != "PRON"]

        for o in dobjs:
            obj_heads += expand_coordination(o)

    seen = set()
    unique = []
    for t in obj_heads:
        if t.i not in seen:
            unique.append(t)
            seen.add(t.i)

    return [subtree_span(t) for t in unique]

def indirect_objects(verb: Token, extended: bool = False) -> List[Span]:
    """
    Return indirect object spans.

    Handles:
    - normal iobj/dative
    - control verbs: allow me to buy
      where "me" becomes nsubj of the lower verb
    """

    verbs = get_verb_chain(verb) if extended else [verb]

    objs: List[Token] = []

    for v in verbs:

        for child in v.children:

            # normal indirect objects
            if child.dep_ in {"iobj", "dative"}:
                objs += expand_coordination(child)

        # control-clause repair
        for child in v.children:

            if child.dep_ in {"xcomp", "ccomp", "advcl"} and child.pos_ == "VERB":

                for gc in child.children:

                    if gc.dep_ == "nsubj" and gc.pos_ in {"PRON", "PROPN"}:
                        objs += expand_coordination(gc)

    # deduplicate
    seen = set()
    unique = []
    for t in objs:
        if t.i not in seen:
            unique.append(t)
            seen.add(t.i)

    return [subtree_span(t) for t in unique]

def prepositional_objects(verb: Token, extended: bool = False) -> List[Span]:
    """
    Return prepositional phrase spans.

    extended=False → only prepositions attached to this verb
    extended=True  → walk verb chain

    Robust extraction: returns the entire `prep` subtree.
    """

    verbs = get_verb_chain(verb) if extended else [verb]

    spans: List[Span] = []
    seen = set()

    for v in verbs:
        for child in v.children:
            logger.debug(f"Checking child {child.text} with dep {child.dep_} for prepositional objects")

            if child.dep_ == "prep":

                span = subtree_span(child)

                if span.start not in seen:
                    spans.append(span)
                    seen.add(span.start)

    return spans

# ---
def extended_noun_phrase(noun_token: Token) -> str:
    """
    Extract extended object phrase.

    Example:
    give up the old house in London
    -> "the old house in London"
    """

    tokens = []

    for t in noun_token.subtree:

        # avoid grabbing verbs from other clauses
        if t.pos_ in {"VERB", "AUX"} and t != noun_token:
            continue

        tokens.append(t)

    tokens = sorted(tokens, key=lambda t: t.i)

    return " ".join(t.text for t in tokens)



# ============================================================
# PASSIVE VOICE
# ============================================================

def is_passive(verb: Token) -> bool:
    """
    Return True if verb is in passive voice.
    """

    for c in verb.children:
        if c.dep_ == "auxpass":
            return True

    return False


def passive_agent(verb: Token) -> Optional[Token]:
    """
    Return agent in passive construction.

    book was written by John
    """
    for child in verb.children:
        if child.dep_ == "agent":
            for obj in child.children:
                if obj.dep_ == "pobj":
                    return obj

    return None


# ============================================================
# PREPOSITIONAL PHRASES
# ============================================================

def prepositions(token: Token) -> List[Token]:
    """
    Return list of preposition tokens attached to a verb, including coordinated prepositions.
    """
    return [c for c in token.children if c.dep_ in {"prep", "agent"}]


def prepositional_phrase(prep: Token) -> Span:
    """
    Return span of prepositional phrase rooted at given preposition token.
    """
    return subtree_span(prep)


# ============================================================
# CLAUSES
# ============================================================

def clausal_complements(verb: Token) -> List[Token]:
    """
    Return list of clausal complement tokens for a given verb.
    """
    return [c for c in verb.children if c.dep_ in {"ccomp", "xcomp"}]


def adverbial_clauses(verb: Token) -> List[Token]:
    """
    Return list of adverbial clause tokens for a given verb.
    """
    return [c for c in verb.children if c.dep_ == "advcl"]


def clause_tokens(root: Token) -> List[Token]:
    """
    Return tokens belonging to clause rooted at verb.
    """
    tokens = list(root.subtree)
    return sorted(tokens, key=lambda t: t.i)


def clause_span(root: Token) -> Span:
    """ 
    Return span covering clause rooted at verb.
    """
    return subtree_span(root)

# ============================================================
# CHAINS
# ============================================================
def get_xcomp_chain(verb: Token) -> List[Token]:
    """
    Follow xcomp verbs (control/raising verbs).

    Example:
    need -> give
    want -> buy
    try -> escape
    """
    chain = []
    current = verb

    while True:
        next_verb = None

        for child in current.children:
            if child.dep_ == "xcomp" and child.pos_ in {"VERB", "AUX"}:
                next_verb = child
                break

        if not next_verb:
            break

        chain.append(next_verb)
        current = next_verb

    return chain

def get_root_chain(token: Token) -> List[Token]:
    """
    Follow head tokens up to the root.
    """
    chain = []
    current = token
    while current.head != current:
        chain.append(current)
        current = current.head
    chain.append(current)  # add the root
    return list(reversed(chain))

def chain_to_text(chain: List[Token]) -> str:
    """
    Convert a chain of tokens (including their subtrees except the root) to a sentence.
    """
    if not chain:
        return ""
    last_token = chain[-1]
    # Collect all tokens from the root and all subtrees in the chain, but avoid duplicates
    token_set = set()
    tokens = []
    # start from the end

    for el in reversed(chain):
        # kwhen we hit a clause dependency we break the chain
        if el != last_token and el.dep_ in {"ccomp", "xcomp", "advcl"}:
            break
        # only collect tokens which index is smaller than last tokens index
        if el == chain[0]:
            # if el.i not in token_set and el.i <= last_token.i:
            #     tokens.append(el)
            #     token_set.add(el.i)
            pass
        else:
            for t in el.subtree:
                if t.i not in token_set and t.i <= last_token.i:
                    tokens.append(t)
                    token_set.add(t.i)
    # add the last tokens subtree
    for t in last_token.subtree:
        if t.i not in token_set:
            tokens.append(t)
            token_set.add(t.i)
    tokens.sort(key=lambda t: t.i)
    return " ".join([t.text for t in tokens])


def get_verb_chain(head: Token) -> List[Token]:
    """
    Return verb chain starting from the head verb.

    Handles control / raising chains such as:

        need to allow
        allow me to buy
        try to start to build
        want to try to start to build

    Robust against parser label noise.
    """

    chain: List[Token] = []
    stack = [head]

    while stack:

        current = stack.pop()

        if current not in chain:
            chain.append(current)

        children = [
            c
            for c in current.children
            if c.dep_ in {"xcomp", "ccomp", "advcl"}
            and c.pos_ in {"VERB", "AUX"}
        ]

        # maintain sentence order
        children = sorted(children, key=lambda t: t.i, reverse=True)

        stack.extend(children)

    return sorted(chain, key=lambda t: t.i)

# ============================================================
# NOUN PHRASES
# ============================================================


def expand_coordination(token: Token) -> List[Token]:
    """
    Return token + coordinated tokens.
    """

    tokens = [token]

    for child in token.children:
        if child.dep_ == "conj":
            tokens.append(child)

    return sorted(tokens, key=lambda t: t.i)


# def is_passive(verb: Token) -> bool:

#     for child in verb.children:
#         if child.dep_ == "auxpass":
#             return True

#     return False


# def passive_agent(verb: Token):

#     for child in verb.children:

#         if child.dep_ == "agent":

#             for pobj in child.children:
#                 if pobj.dep_ == "pobj":
#                     return pobj

#     return None




# ============================================================
# VERB PHRASES
# ============================================================

def auxiliaries(verb: Token) -> List[Token]:
    """
    Return auxiliary verbs attached to a verb.
    """
    return [c for c in verb.children if c.dep_ in {"aux", "auxpass"}]


def particles(verb: Token) -> List[Token]:
    """ 
    Return particles attached to a verb (for phrasal verbs).
    """
    return [c for c in verb.children if c.dep_ == "prt"]


def negations(verb: Token) -> List[Token]:
    """ 
    Return negations attached to a verb.
    """
    return [c for c in verb.children if c.dep_ == "neg"]


def verb_phrase(verb: Token, extended: bool = False) -> Span:
    """
    Extract verb phrase.

    extended=False → only lexical predicate
    extended=True  → full auxiliary/control chain

    Handles cases like:
    might have been trying to open up
    should not have tried to start to build
    """

    chain = get_verb_chain(verb)

    logger.debug(f"Verb chain: {[v.text for v in chain]}")

    # lexical verb = last element
    verbs = chain if extended else [chain[-1]]

    tokens = []

    for v in verbs:

        tokens.append(v)

        for child in v.children:

            if child.dep_ in {"aux", "auxpass", "neg", "prt"}:
                tokens.append(child)

    # also include auxiliaries attached to higher verbs
    if extended:
        for v in chain:
            for child in v.children:
                if child.dep_ in {"aux", "auxpass", "neg"}:
                    tokens.append(child)

    tokens = sorted(set(tokens), key=lambda t: t.i)

    return tokens_to_span(tokens)


def phrasal_verb(head: Token) -> tuple[list[str], str]:
    """
    Return (control_chain, lexical_predicate)

    Example
    -------

    do not need to give up to buy
    -> (["need", "give_up"], "buy")
    """

    chain = get_verb_chain(head)

    verbs = []

    for verb in chain:

        lemma = verb.lemma_

        prts = particles(verb)

        if prts:
            lemma += "_" + "_".join(p.text.lower() for p in prts)

        verbs.append(lemma)

    lexical = verbs[-1]
    controls = verbs[:-1]

    return controls, lexical


# ============================================================
# DEBUG
# ============================================================

def print_tree(token: Token, depth=0):
    """
    Print dependency tree for a token and its subtree.
    """

    print("  " * depth + f"{token.text} ({token.dep_})")

    for child in token.children:
        print_tree(child, depth + 1)

def unique_spans(spans):
    seen = set()
    unique = []

    for s in spans:
        if s.start not in seen:
            unique.append(s)
            seen.add(s.start)

    return unique
# ============================================================
# SMOKE TEST
# ============================================================

if __name__ == "__main__":
    import spacy
    import spacyExtra.utils as su

    from spacyExtra.pretty import pretty

    logger.debug("Running smoke test for spacyExtra.utils")

    nlp = spacy.load("en_core_web_lg")

    doc = nlp("John and Mary do not need at all to allow me to buy in December their old house in London.")
    pretty(console, doc)
    print("Original text:", doc.text)
    root = su.get_root(doc)

    print("Root:", root.text)

    print("Verb phrase:", su.verb_phrase(root, extended=True).text)
    print("Phrasal verb:", su.phrasal_verb(root))

    print("Subjects:")
    for s in unique_spans(subjects(root)):
        print("-", s.text)


    print("Objects:")
    for o in su.objects(root, extended=True):
        print("-", o.text)

    print("Indirect Objects:")
    for io in su.indirect_objects(root, extended=True):
        print("-", io.text)

    print("Prepositional Objects:")
    for prep in unique_spans(su.prepositional_objects(root, extended=True)):
        print("-", prep.text)