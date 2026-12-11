from collections import deque
import numpy as np

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
UNKNOWN = -1
ROBOT = 3
FREE = (0, 2, ROBOT)


def neighbors(position, shape):
    row, column = position
    height, width = shape
    for action, (row_change, column_change) in enumerate(MOVES):
        next_row = row + row_change
        next_column = column + column_change
        if 0 <= next_row < height and 0 <= next_column < width:
            yield action, (next_row, next_column)


def find_frontiers(observation):
    obs = np.asarray(observation)
    if obs.ndim != 2:
        raise ValueError('Expected a 2D occupancy grid')
    frontiers = set()
    free_cells = np.argwhere(np.isin(obs, FREE))
    for row, column in free_cells:
        position = (int(row), int(column))
        for _, neighbor in neighbors(position, obs.shape):
            if obs[neighbor] == UNKNOWN:
                frontiers.add(position)
                break
    return frontiers


def bfs_action(observation):
    obs = np.asarray(observation)
    positions = np.argwhere(obs == ROBOT)
    if len(positions) != 1:
        raise ValueError('Observation must contain exactly one robot location (3)')
    start = tuple(map(int, positions[0]))
    frontiers = find_frontiers(obs)
    queue = deque([(start, None)])
    visited = {start}
    while queue:
        current, first_action = queue.popleft()
        if current != start and current in frontiers:
            return first_action
        for action, nxt in neighbors(current, obs.shape):
            if nxt not in visited and obs[nxt] in FREE:
                visited.add(nxt)
                if first_action is None:
                    queue.append((nxt, action))
                else:
                    queue.append((nxt, first_action))
    return None


class FrontierExplorer:
    def act(self, observation):
        return bfs_action(observation)
