import logging
from typing import Optional

if __name__ == "__main__":
    from ..log import logger
else:
    logger = logging.getLogger(__name__)

import spacy
from spacy.tokens import Doc, Token
from rich.console import Console
from rich.tree import Tree
from rich.text import Text
from rich.table import Table


def pretty(console: Console, doc: Doc) -> None:
    """
    Pretty print a spaCy dependency tree with lemma, POS, and dependency labels.
    
    Args:
        console (rich.console.Console): Rich console for formatted output
        doc (spacy.tokens.Doc): The spaCy parsed document to visualize
    """
    if not isinstance(doc, Doc):
        raise TypeError("Second argument must be a spaCy Doc object")
    
    # Find root tokens (there may be multiple in complex sentences)
    roots = [token for token in doc if token.dep_ == "ROOT"]
    
    if not roots:
        console.print("[red]No root tokens found in the dependency tree[/red]")
        return
    
    console.print(f"[bold blue]Dependency Tree for:[/bold blue] [dim]'{doc.text.replace("'", "\\'")}'[/dim]\n")
    
    for root in roots:
        tree = Tree(_format_token(root))
        _build_subtree(tree, root)
        console.print(tree)
        console.print()


def _format_token(token: Token) -> Text:
    """
    Format a token with lemma, POS, and dependency information.
    
    Args:
        token (spacy.tokens.Token): The token to format
        
    Returns:
        rich.text.Text: Formatted text representation of the token
    """
    text = Text()
    
    # Token text in bold
    text.append(f"'{token.text}'", style="bold cyan")
    text.append(" ")
    
    # Lemma
    text.append(f"[{token.lemma_}]", style="green")
    text.append(" ")
    
    # POS tag
    text.append(f"{token.pos_}", style="yellow")
    text.append(" ")
    
    # Dependency relation
    text.append(f"({token.dep_})", style="magenta")
    
    return text


def _build_subtree(tree_node: Tree, token: Token) -> None:
    """
    Recursively build the dependency subtree for a token.
    
    Args:
        tree_node (rich.tree.Tree): The tree node to add children to
        token (spacy.tokens.Token): The token whose children to process
    """
    # Sort children by their position in the sentence for better readability
    children = sorted(token.children, key=lambda child: child.i)
    
    for child in children:
        child_node = tree_node.add(_format_token(child))
        _build_subtree(child_node, child)


def show_subtree_table(console: Console, token: Token) -> None:
    """
    Display a detailed table showing all tokens in a given token's subtree.
    Shows token text, POS tag, dependency relation, and syntactic head.
    
    Args:
        console (rich.console.Console): Rich console for formatted output
        token (spacy.tokens.Token): The token whose subtree to display
    """
    phrase_table = Table(show_header=True, header_style="bold magenta")
    phrase_table.add_column("Token", style="cyan")
    phrase_table.add_column("POS", style="yellow")
    phrase_table.add_column("Dependency", style="green")
    phrase_table.add_column("Head", style="dim")
    
    subtree_tokens = list(token.subtree)
    subtree_tokens.sort(key=lambda t: t.i)
    
    for tok in subtree_tokens:
        phrase_table.add_row(
            f"'{tok.text}'", 
            tok.pos_, 
            tok.dep_, 
            f"'{tok.head.text}'"
        )
    
    console.print(phrase_table)
    
def replace_token_text(token, new_text):
    doc = token.doc

    words = [t.text for t in doc]
    words[token.i] = new_text

    return " ".join(words)
    

# Example usage and testing
if __name__ == "__main__":
    console = Console()
    nlp = spacy.load("en_core_web_sm")
    
    # Test sentences with different complexity levels
    test_sentences = [
        "The cat sat on the mat.",
        "She quickly gave her old friend a beautiful gift yesterday.",
        "Although he wanted to leave early, John decided to stay for the meeting.",
        "The students who were studying said they needed books that help them learn.",
    ]
    
    console.print("[bold green]Dependency Tree Visualization Examples[/bold green]\n")
    
    for i, sentence in enumerate(test_sentences, 1):
        console.print(f"[bold blue]Example {i}:[/bold blue]")
        doc = nlp(sentence)
        pretty(console, doc)
        console.print("-" * 60)