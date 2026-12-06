"""All notebook cells, in order: a list of ("md" | "code", text)."""
from cells_calculator import CELLS_CALCULATOR
from cells_part1 import CELLS_PART1
from cells_part2 import CELLS_PART2

CELLS: list[tuple[str, str]] = [*CELLS_PART1, *CELLS_CALCULATOR, *CELLS_PART2]
