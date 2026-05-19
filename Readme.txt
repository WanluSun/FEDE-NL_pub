## Example: Training on the CIFAR-10 Dataset

This section uses the CIFAR-10 dataset as an example.

First, set the FL system parameters and runtime parameters according to your experimental requirements. These parameters correspond to the settings in the pink blocks of the Simulink model and the hyperparameter settings in the `.m` file, respectively.

Then, run the following MATLAB script from the main MATLAB window:
FL_cifar10_CNN_minEnergy.m

The program will first perform nonlinear optimization. Then, based on the obtained optimization results, it will execute the federated learning process. After the training is completed, the program will generate the energy landscape.