# CS370_Project_Two
## Human and Machine Pathfinding

Starting in the upper-left corner, I would scan the grid for open corridors and look for a way to reach the treasure in the lower-right corner. I would rule out walls and dead ends, then trace a route through the remaining junctions. If a corridor led away from the goal or ended at a wall, I would return to the last intersection and try another direction. Seeing the whole grid would let me compare routes before moving.

The pirate receives a flattened view of the grid and a marker for its current position. During training, the maze resets at a randomly selected free cell. The agent observes the state, picks a move, receives a reward, and observes the resulting state. The human and the pirate both use feedback to favor promising routes. A human can plan several moves ahead by inspecting the maze, while the pirate develops that preference over repeated episodes by estimating the future return of each action (Sutton & Barto, 2018).

## Exploration, Exploitation, and Rewards

Exploration samples a legal move at random. Exploitation selects the move with the highest predicted Q-value. I began with 100% exploration, multiplied epsilon by 0.995 after each episode, and kept a 5% floor. Early exploration helps the pirate discover corridors while its Q-values are still developing. For this fixed maze, a late-training balance of 95% greedy decisions and 5% random draws gives the agent experience following its learned routes while still trying other moves. The completion check uses a fully greedy policy (Sutton & Barto, 2018).

## Deep Q-Learning Implementation

The treasure earns +1. The ordinary step cost of −0.04 and revisit penalty discourage wandering. Discounting future rewards favors reaching the treasure sooner (Sutton & Barto, 2018).

My Keras network reads the 8-by-8 maze as 64 inputs. Two dense layers with 64 units each and PReLU activations feed four linear outputs, one per movement direction. The replay buffer stores the previous state, action, reward, next state, and terminal flag. After each move, I draw a batch of 32 transitions to update the network. Mixing earlier and recent experiences reduces the influence of consecutive moves from a single route (Mnih et al., 2015).

For a terminal transition, the target is the immediate reward. For any other transition, the target is the reward plus 0.95 times the largest next-state Q-value predicted by a separate target network. Adam minimizes mean squared error between the online network’s predictions and the replay targets. I copy online weights into the target network every 50 updates, so the target does not change after every gradient step. This follows the replay and target-network approach described by Mnih et al. (2015).

## Results and Tradeoffs

In Codio, the pirate achieved a **100% win rate** over the last 32 training episodes and passed the greedy completion check at **epoch 473**. Training took **10.47 minutes**. The completion check verified that the pirate could reach the treasure from every eligible starting cell. A separate test from `(0, 0)` reached the treasure at `(7, 7)`. Training produced a policy for this maze. Its performance in a new maze or against a human player remains untested.

## References

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature, 518*(7540), 529–533. [https://doi.org/10.1038/nature14236](https://doi.org/10.1038/nature14236)

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.
