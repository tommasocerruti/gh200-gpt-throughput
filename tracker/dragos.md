## Week 0
Submitted the proposal [initial proposal](./week0/proposal_challenge1.pdf).

## Week 1
Got familiar with the project codebase, set the repo up on the cluster and did some initial runs.

## Week 2
Run baseline models (350m, 760m, 1.5b) in throughput mode to compute the number of steps for a 30 mins run.

## Week 3


## Week 4
Got the initial loss curve for the 3 models based on the number of steps (relative to 30 mins).All three models show similar convergence behavior, with steadily decreasing training loss and no instability. The 760M model achieves the lowest validation loss (~2.36), outperforming both the smaller 350M (~2.48) and the larger 1.5B (~2.44) models under the fixed training budget. This suggests that, within the limited number of steps, the mid-sized model makes the most efficient use of compute.
## Week 5
We will now stick with the 760m model and try to do some optimisations in order to improve the loss. 
1. Change the LR schedule 
2. Add dropout
3. Change evaluation interval for beter quantitative results
4. Change MBS to 8 (Megatron-LM will automatically modify grad acc steps so no need to change nr of training steps)

Conclusion:\
Introducing a cosine learning rate schedule and dropout slightly degraded both training and validation loss under the fixed compute budget. This is likely due to the short training duration, where learning rate decay reduces optimization progress too early and dropout introduces additional noise. These techniques are typically beneficial in longer training regimes but can hinder convergence in short runs.

## Week 6

Since we modified multiple hyperparameters at once, it is difficult to attribute the observed performance changes to any single factor. Therefore, we conduct an ablation study where we vary one hyperparameter at a time while keeping all others fixed. We start with the learning rate, as it is one of the most influential hyperparameters for training stability and convergence, especially under a constrained training budget.

## Week 7

