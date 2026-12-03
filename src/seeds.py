"""Canonical seed list: the only seed declaration in this repository. 42
followed by 0 through 8. Import CANONICAL; declare no other seed set."""
CANONICAL = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]


def parse(arg):
    """Parse an explicit comma-separated seed override into a list of ints."""
    return [int(x) for x in str(arg).split(',')]

STUDY = (0, 1, 2)
"""The three deposited hyperparameter searches, identified by the seed each was
run under. Not a sweep: these name existing databases, so they are fixed."""
