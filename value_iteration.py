from main import gridworld


class value_iteration:
    def __init__(self, env, theta, gamma): # theta threshold for convergence, gamma discount factor
        self.env = env
        self.theta = theta
        self.gamma = gamma
        self.V = {s: 0.0 for s in env.states()} # state-value function, initialized to zero for all states
        self.policy = {} # filled in after V converges

    def _action_values(self, state):

        # helper: return a dict { action: Q(state, action) } using current self.V
        action_values = {}
        for action in self.env.actions:
            next_state, reward = self.env.transition(state, action)
            action_values[action] = reward + self.gamma * self.V[next_state] # Q(s, a) = R(s, a) + gamma * V(next_state)
        return action_values

    def run(self, max_iterations=1000):
        # part 1 -- Bellman sweep until convergence
        while max_iterations > 0:
            delta = 0
            for state in self.env.states():
                v = self.V[state]
                action_values = self._action_values(state)
                best_action_value = max(action_values.values())
                self.V[state] = best_action_value
                delta = max(delta, abs(v - best_action_value))

            if delta < self.theta:
                break
            max_iterations -= 1

        # part 2 -- greedy policy extraction from converged V
        for state in self.env.states():
            q = self._action_values(state)
            self.policy[state] = max(q, key=q.get)

    def render(self):
        arrows = {'up': '^', 'down': 'v', 'left': '<', 'right': '>', 'stay': '.'}
        env = self.env

        print("V*:")
        for x in range(env.rows):
            row = []
            for y in range(env.cols):
                if (x, y) in env.walls:
                    row.append("  ##  ")
                else:
                    row.append(f"{self.V[(x, y)]:6.2f}")
            print(" ".join(row))
        print()

        print("pi*:")
        for x in range(env.rows):
            row = []
            for y in range(env.cols):
                if (x, y) == env.goal:
                    row.append('*')
                elif (x, y) in env.walls:
                    row.append('#')
                else:
                    row.append(arrows[self.policy[(x, y)]])
            print(" ".join(row))


if __name__ == "__main__":
    env = gridworld(rows=4, cols=5, start=(3, 0), goal=(0, 4), seed=1337)
    vi = value_iteration(env, theta=1e-4, gamma=0.9)
    vi.run()
    vi.render()
