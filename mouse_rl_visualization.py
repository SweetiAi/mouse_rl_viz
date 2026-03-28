import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time # For pausing between frames

# --- Maze Setup ---
ROWS, COLS = 5, 5
CHEESE = (4, 4)
WALLS = {(1, 1), (2, 3), (3, 1)}
ACTIONS = {
    0: (-1, 0),  # up
    1: (1, 0),   # down
    2: (0, -1),  # left
    3: (0, 1)    # right
}

# --- Q-learning Hyperparameters ---
alpha = 0.1


gamma = 0.95
epsilon = 0.2
episodes = 400

# --- Q-table Initialization ---
Q = np.zeros((ROWS, COLS, 4))

# --- Helper Functions ---
def valid(pos):
    return (0 <= pos[0] < ROWS and
            0 <= pos[1] < COLS and
            pos not in WALLS)

def step(state, action):
    move = ACTIONS[action]
    next_state_candidate = (state[0] + move[0], state[1] + move[1])

    if not valid(next_state_candidate):
        next_state = state # Stay in place if hitting wall
    else:
        next_state = next_state_candidate

    reward = -1
    done = False

    if next_state == CHEESE:
        reward = 10
        done = True

    return next_state, reward, done

# --- Q-learning Training ---
print("Training the mouse...")
for ep in range(episodes):
    
    state = (0, 0)
    while True:
        if random.random() < epsilon:
            action = random.choice(list(ACTIONS.keys()))
        else:
            # Use current Q-values to pick the best action
            # Add small noise to break ties randomly if needed
            q_values = Q[state[0], state[1]]
            if np.all(q_values == q_values[0]): # All values are same
                action = random.choice(list(ACTIONS.keys()))
            else:
                action = np.argmax(q_values)

        next_state, reward, done = step(state, action)

        # Q-learning update rule
        best_next_action_value = np.max(Q[next_state[0], next_state[1]])
        Q[state[0], state[1], action] += alpha * (
            reward + gamma * best_next_action_value - Q[state[0], state[1], action]
        )

        state = next_state

        if done:
            break
print("Training finished.")

# --- Determine the Optimal Path After Training ---
state = (0, 0)
path = [state]
print("Determining learned path...")
while state != CHEESE:
    # Act greedily based on the learned Q-table
    q_values = Q[state[0], state[1]]
    if np.all(q_values == q_values[0]): # If all actions have same value, pick randomly
        action = random.choice(list(ACTIONS.keys()))
    else:
        action = np.argmax(q_values)

    state, _, _ = step(state, action)
    path.append(state)
print(f"Learned path: {path}")

# --- Visualization using Matplotlib ---
print("Creating visualization...")

fig, ax = plt.subplots(figsize=(6, 6))
ax.set_xlim(0, COLS)
ax.set_ylim(0, ROWS)
ax.set_xticks(np.arange(0, COLS + 1, 1))
ax.set_yticks(np.arange(0, ROWS + 1, 1))
ax.grid(True)

# Draw walls
for r, c in WALLS:
    rect = patches.Rectangle((c, r), 1, 1, linewidth=0, facecolor='gray')
    ax.add_patch(rect)

# Draw cheese
cheese_rect = patches.Rectangle((CHEESE[1], CHEESE[0]), 1, 1, linewidth=0, facecolor='gold')
ax.add_patch(cheese_rect)
ax.text(CHEESE[1] + 0.5, CHEESE[0] + 0.5, '🧀', ha='center', va='center', fontsize=20)

# Mouse placeholder (will be updated)
mouse_circle = patches.Circle((0.5, 0.5), 0.3, facecolor='blue', alpha=0.7)
ax.add_patch(mouse_circle)
ax.text(0.5, 0.5, '🐭', ha='center', va='center', fontsize=16)

plt.title("Mouse's Path to Cheese")
plt.gca().invert_yaxis() # Origin at top-left

# Animate the path
for i, (r, c) in enumerate(path):
    # Update mouse position
    mouse_circle.center = (c + 0.5, r + 0.5)

    # Highlight current path segment
    ax.plot([path[j][1] + 0.5 for j in range(i+1)],
            [path[j][0] + 0.5 for j in range(i+1)],
            marker='o', markersize=5, color='red', linewidth=2, linestyle='-')

    plt.draw()
    plt.pause(0.5) # Pause for 0.5 seconds to show movement

    # If it's the last step (cheese), keep it visible for a bit longer
    if i == len(path) - 1:
        time.sleep(2)

print("Visualization complete.")
plt.show()