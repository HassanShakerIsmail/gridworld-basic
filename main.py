import random

class gridworld:
    actions = ['up', 'down', 'left', 'right', 'stay']
    def __init__(self, rows, cols, start, goal, wall_prob=0.2, seed=None):
        # initalize 2D gridworld environment, rows = nrows, cols = ncols, start =(x,y), goal = (x,y) tuples
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal
        self.taken_actions = [] # action history

        # reward grid: -1 step cost everywhere, +10 at the goal
        self.grid = [[-1 for _ in range(cols)] for _ in range(rows)]
        self.grid[goal[0]][goal[1]] = 10

        # local RNG so a given seed reproduces the same wall layout
        # without disturbing the global random state
        rng = random.Random(seed)

        # randomly designate impassable cells, controllable by parameter (never on start or goal)
        self.walls = set()
        for x in range(rows):
            for y in range(cols):
                if (x, y) == start or (x, y) == goal:
                    continue
                if rng.random() < wall_prob:
                    self.walls.add((x, y))
        self.agent = start # starting (x,y)

    def reset(self):
        # reset the agent to the start position and return initial state
        self.agent = self.start
        self.taken_actions = []
        return self.agent # return agent's position i.e the start (x,y)
    
    def states(self):
        # return list of all possible states (agent positions) in the gridworld
        return [(x, y) for x in range(self.rows) for y in range(self.cols) if (x, y) not in self.walls]
    
    def transition(self, state, action):
        # pure model-query: given (state, action), return (next_state, reward)
        # without mutating self.agent. used by DP algorithms like value iteration.
        if action not in self.actions:
            raise ValueError("Invalid action. Valid actions are: 'up', 'down', 'left', 'right'")

        # goal is absorbing/terminal: stays in place, no further reward
        if state == self.goal:
            return state, 0

        x, y = state
        nx, ny = x, y
        if action == 'up':
            nx -= 1
        elif action == 'down':
            nx += 1
        elif action == 'left':
            ny -= 1
        elif action == 'right':
            ny += 1

        # accept the move only if it stays in bounds and isn't a wall;
        # otherwise the agent stays in place (consistent with step()).
        if 0 <= nx < self.rows and 0 <= ny < self.cols and (nx, ny) not in self.walls:
            next_state = (nx, ny)
        else:
            next_state = (x, y)

        reward = self.grid[next_state[0]][next_state[1]]
        return next_state, reward

        

    def step(self, action): # actually take the action and update the agent's position, return new state, reward, done
        if action not in self.actions:
            raise ValueError("Invalid action. Valid actions are: 'up', 'down', 'left', 'right'")
        
        if self.agent == self.goal:
            # already at the goal, no further reward, stays in place, the episode is over
            return self.agent, 0, True

        x, y = self.agent
        if action == 'up':
            x -= 1
        elif action == 'down':
            x += 1
        elif action == 'left':
            y -= 1
        elif action == 'right':
            y += 1

        # if move would leave the grid or hit a wall, agent stays in place
        if 0 <= x < self.rows and 0 <= y < self.cols and (x, y) not in self.walls:
            self.agent = (x, y)

        self.taken_actions.append(action)
        reward = self.grid[self.agent[0]][self.agent[1]]
        done = self.agent == self.goal
        return self.agent, reward, done # return new state (agent's position), reward, and done flag


    def render(self):
        # A=agent, G=goal, S=start, #=wall, .=empty
        # agent symbol wins on overlap so its position is always visible
        sep = "  +" + "---+" * self.cols
        header = "    " + "   ".join(str(c) for c in range(self.cols))
        print(header)
        print(sep)
        for x in range(self.rows):
            cells = []
            for y in range(self.cols):
                if (x, y) == self.agent:
                    ch = 'A'
                elif (x, y) == self.goal:
                    ch = 'G'
                elif (x, y) == self.start:
                    ch = 'S'
                elif (x, y) in self.walls:
                    ch = '#'
                else:
                    ch = '.'
                cells.append(ch)
            print(f"{x} | " + " | ".join(cells) + " |")
            print(sep)
        print("legend: A=agent  S=start  G=goal  #=wall  .=empty")


if __name__ == "__main__":
    env = gridworld(rows=4, cols=5, start=(3, 0), goal=(0, 4), seed=1337)
    env.reset()
    env.render()
    total_reward = 0
    while True:
        action = input("action (up/down/left/right/stay, or 'exit'): ").strip().lower()
        if action == "exit":
            break
        try:
            state, reward, done = env.step(action)
        except ValueError as e:
            print(e)
            continue
        total_reward += reward
        env.render()
        print(f"state={state}  reward={reward}  total={total_reward}")
        if done:
            print("reached the goal! type 'exit' to quit, anything else to reset.")
            if input().strip().lower() == "exit":
                break
            env.reset()
            total_reward = 0
            env.render()
