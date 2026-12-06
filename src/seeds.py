"""Canonical seed list: the only seed declaration in this repository. 42
followed by 0 through 8. Import CANONICAL; declare no other seed set."""
CANONICAL = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]


def parse(arg):
    """Parse an explicit comma-separated seed override into a list of ints."""
    return [int(x) for x in str(arg).split(',')]

STUDY = (0, 1)
"""The two hyperparameter-search studies, identified by the seed each is run
under: the declared budget is two studies of one thousand trials each. Both the
search and its analysis read these seeds from here, not a private constant."""
