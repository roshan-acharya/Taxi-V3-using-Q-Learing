import gymnasium as gym
import numpy as np
from IPython.display import clear_output
import time
env = gym.make("Taxi-v3", render_mode="human")
state, info = env.reset()
print(env.render())


q_table=np.zeros((env.observation_space.n, env.action_space.n))

#Hyperparameters
alpha=0.1
gamma=0.8
epsilon=0.1

#Random generator
rng=np.random.default_rng()

#Q-learning algorithm
for i in range(10000):
    state,info=env.reset()
    done=False

    while not done:
        if rng.random()<epsilon:
            action=env.action_space.sample()
        else:
            action=np.argmax(q_table[state])

        next_state,reward,terminated,truncated,info=env.step(action)
        done=terminated or truncated
        current_value=q_table[state,action]
        next_max=np.max(q_table[next_state])

        q_table[state,action]=current_value+alpha*(reward+gamma*next_max-current_value)


print("Running trained agent...\n")
state, info = env.reset()
done = False

while not done:
    clear_output(wait=True)

    print(env.render()) 
    action = np.argmax(q_table[state])
    time.sleep(0.5)

    next_state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    print("\nReward:", reward)
    
    state = next_state

print("\nEpisode finished.")