#!/usr/bin/env python3

"""
RBE/CS549 Spring 2022: Computer Vision
Homework 0: Alohomora: Phase 2 Starter Code

Colab file can be found at:
    https://colab.research.google.com/drive/1FUByhYCYAfpl8J9VxMQ1DcfITpY8qgsF

Author(s):
Shilpa Thakur (sthakur@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Instructor:
Prof. Nitin J. Sanket (nsanket@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Code adapted from CMSC733 at the University of Maryland, College Park.
"""


# Dependencies:
# opencv, do (pip install opencv-python)
# skimage, do (apt install python-skimage)


import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import torchvision
import torchvision.transforms as tf
import argparse
from sklearn.metrics import confusion_matrix
from Network.Network import BasicModel, ImprovedModel, DenseNet, ResNet, ResNeXT
from Misc.MiscUtils import *
from Misc.DataUtils import *

# Don't generate pyc codes
sys.dont_write_bytecode = True

# Folder path to store all the outputs such as plots.
outputs_path = './Code/Outputs/'

# Text file path to store the predicted output.
LabelsPathPred = './Code/TxtFiles/PredOut.txt' # Path to save predicted labels


def SetupAll():
    """
    Outputs:
    ImageSize - Size of the Image
    """   
    # Image Input Shape
    ImageSize = [32, 32, 3]

    return ImageSize


def StandardizeInputs(Img):
    ##########################################################################
    # Add any standardization or cropping/resizing if used in Training here!
    ##########################################################################

    #standardization has been in code main()
    return Img


def ReadImages(Img):
    """
    Outputs:
    I1Combined - I1 image after any standardization and/or cropping/resizing to ImageSize
    I1 - Original I1 image for visualization purposes only
    """    
    I1 = Img
    
    if(I1 is None):
        # OpenCV returns empty list if image is not read! 
        print('ERROR: Image I1 cannot be read')
        sys.exit()
        
    I1S = StandardizeInputs(np.float32(I1))

    I1Combined = np.expand_dims(I1S, axis=0)

    return I1Combined, I1


def Accuracy(Pred, GT):
    """
    Inputs: 
    Pred are the predicted labels
    GT are the ground truth labels
    Outputs:
    Accuracy in percentage
    """
    return (np.sum(np.array(Pred)==np.array(GT))*100.0/len(Pred))


def ReadLabels(LabelsPathTest, LabelsPathPred):
    if(not (os.path.isfile(LabelsPathTest))):
        print('ERROR: Test Labels do not exist in '+LabelsPathTest)
        sys.exit()
    else:
        LabelTest = open(LabelsPathTest, 'r')
        LabelTest = LabelTest.read()
        LabelTest = map(float, LabelTest.split())

    if(not (os.path.isfile(LabelsPathPred))):
        print('ERROR: Pred Labels do not exist in '+LabelsPathPred)
        sys.exit()
    else:
        LabelPred = open(LabelsPathPred, 'r')
        LabelPred = LabelPred.read()
        LabelPred = map(float, LabelPred.split())
        
    return LabelTest, LabelPred


def generate_confusion_matrix(true_label_list, pred_label_list, used_model_name, used_data_set_name):
    """
    Inputs:
    true_label_list - True labels.
    pred_label_list - Predicted labels.
    used_model_name - Name of the model for which confusion marix plotted.
    used_data_set_name - Name of the data set used for plotting the confusion matrix.
    """

    # Get the confusion matrix using sklearn.
    conf_mat = confusion_matrix(y_true= list(true_label_list),
                                y_pred= list(pred_label_list))

    # Plot and save the confusion matrix.
    plt.figure(figsize=(10, 10))
    sns.heatmap(conf_mat,
                annot= True,
                fmt= "d",
                cmap= "Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(used_model_name + " Confusion Matrix on " + used_data_set_name)
    # plt.show()
    plt.savefig(outputs_path + used_model_name + '_' + used_data_set_name + '_Confusion_Matrix.png')
    plt.close()


def TestOperation(ImageSize, ModelPath, TestSet, LabelsPathPred):
    """
    Inputs:
    ImageSize is the size of the image
    ModelPath - Path to load trained model from
    TestSet - The test dataset
    LabelsPathPred - Path to save predictions

    Outputs:
    Predictions written to /content/data/TxtFiles/PredOut.txt
    """
    # Predict output with forward pass, MiniBatchSize for Test is 1
    # model = BasicModel(InputSize= 3, OutputSize = 10)
    # model = ImprovedModel(InputSize= 3, OutputSize= 10)
    # model = DenseNet()
    model = ResNet(3, 10)
    # model = ResNeXT()

    # Note the name of the model to include in the title of the associated outputs.
    active_model_name = 'ResNet'
    
    CheckPoint = torch.load(ModelPath)
    # Optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3, weight_decay = 1e-4)
    model.load_state_dict(CheckPoint['model_state_dict'])
    # Optimizer.load_state_dict(CheckPoint['optimizer_state_dict'])
    model.eval()
    print('\nNumber of parameters in this model: %d' % len(model.state_dict().items()))
    total_params = sum(param.numel() for param in model.parameters())
    print('Parameters', total_params)
    label_list = []
    pred_list = []
    OutSaveT = open(LabelsPathPred, 'w')

    for count in range(len(TestSet)): 
        Img, Label = TestSet[count]
        label_list.append(Label)
        # Img, ImgOrg = ReadImages(Img)
        PredT = model(Img.unsqueeze(0))
        # print(PredT.shape)
        PredT = torch.argmax(PredT, dim =1).item()
        pred_list.append(PredT)

        OutSaveT.write(str(PredT)+'\n')
    OutSaveT.close()

    return label_list, pred_list, active_model_name


def main():
    """
    Inputs: 
    None

    Outputs:
    Prints out the confusion matrix with accuracy
    """

    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--ModelPath', dest='ModelPath', default='./Code/Checkpoints/24_ResNet_model.ckpt', help='Path to load latest model from, Default:ModelPath')    
    Parser.add_argument('--LabelsPath', dest='LabelsPath', default='./Code/TxtFiles/LabelsTest.txt', help='Path of labels file, Default:./TxtFiles/LabelsTest.txt')
    
    Args = Parser.parse_args()
    ModelPath = Args.ModelPath
    LabelsPath = Args.LabelsPath
    
    transform_test = tf.Compose([tf.ToTensor(),
                                tf.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                                ])
    
    TestSet = torchvision.datasets.CIFAR10(root='./Dataset', train=False, download= True, transform=transform_test)
    TrainSet = torchvision.datasets.CIFAR10(root='./Dataset', train=True, download= True, transform=transform_test)

    # Create output folder if it doesn't exist.
    if(not (os.path.isdir(outputs_path))):
       os.makedirs(outputs_path)
    
    # Setup all needed parameters including file reading
    ImageSize = SetupAll()

    # Evaluating model with test set.
    print("\nEvaluating model with test set.")
    true_label_list_test_set, pred_label_list_test_set, used_model_name = TestOperation(ImageSize, ModelPath, TestSet, LabelsPathPred)
    # Plot Confusion Matrix for test set.
    print("\nPlotting confusion matrix for test set ...")
    generate_confusion_matrix(true_label_list_test_set,
                              pred_label_list_test_set,
                              used_model_name,
                              used_data_set_name = 'Test_Set')

    # Evaluating model with train set.
    print("\nEvaluating model with train set.")
    true_label_list_train_set, pred_label_list_train_set, used_model_name = TestOperation(ImageSize, ModelPath, TrainSet, LabelsPathPred)
    # Plot Confusion Matrix for train set.
    print("\nPlotting confusion matrix for train set ...")
    generate_confusion_matrix(true_label_list_train_set,
                              pred_label_list_train_set,
                              used_model_name,
                              used_data_set_name = 'Train_Set')

if __name__ == '__main__':
    main()
