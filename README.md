# Alohomora

Course Homework for RBE549 - Computer Vision (Fall 2022)

Master of Science in Robotics Engineering at [Worcester Polytechnic Institute](https://www.wpi.edu/)


## Requirements:

1. CUDA Toolkit + GPU drivers

2. Pytorch

3. Numpy

4. Matplotlib

5. Opencv


## Usage Guidelines:

### Phase 1:

1. Open 'Alohomora/Phase1/Code'.
2. Run 
```
python3 Wrapper.py
```
3. The outputs will be saved in 'Alohomora/Phase1/Code/Outputs'.

### Phase 2:

#### Training:
1. To start training model open 'Alohomora/Phase2/Code'
2. Run 
```
python3 Train.py
```
3. The CIFAR-10 dataset will be downloaded during the first run.
4. By default DenseNet model is already loaded in the python file.
5. The outputs will be saved in 'Alohomora/Phase2/Code/Outputs'

#### Testing:
1. To check the confusion matrix on the test set follow the below steps.
2. To load respective model, pass the saved model path as command line argument.
E.g. To load DenseNet model, run the following command:
```
python3 Test.py --ModelPath ../Checkpoints_dense/model.ckpt
```
3. The outputs will be saved in 'Alohomora/Phase2/Code/Outputs'

## References

1. https://rbe549.github.io/fall2022/hw/hw0/