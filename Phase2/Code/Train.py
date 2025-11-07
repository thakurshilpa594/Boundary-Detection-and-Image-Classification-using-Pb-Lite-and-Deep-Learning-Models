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


from logging import root
import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets
from torchvision import transforms as tf
from torch.optim import AdamW
from torchvision.datasets import CIFAR10
import cv2
import sys
import os
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import time
from torchvision.transforms import ToTensor
from torch.utils.data.dataloader import DataLoader
from torch.utils.data import random_split
import argparse
from Network.Network import BasicModel, ImprovedModel,DenseNet, ResNet, ResNeXT
from Misc.MiscUtils import *
from Misc.DataUtils import *

# Don't generate pyc codes
sys.dont_write_bytecode = True

# Folder path to store all the outputs such as plots.
outputs_path = './Code/Outputs/'


def GenerateBatch(TrainSet, TestSet, MiniBatchSize):
    """
    Inputs: 
    TrainSet - Variable with folder path to training data files.
    TestSet - Variable with folder path to test data files.
    MiniBatchSize - The size of the mini batches.
   
    Outputs:
    train_batch_set - Batch of training images.
    test_batch_set - Batch of test images.
    """
    
    torch.manual_seed(42)
    train_batch_set = DataLoader(TrainSet, MiniBatchSize, shuffle= True)
    test_batch_set = DataLoader(TestSet, MiniBatchSize)

    return train_batch_set, test_batch_set


def PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile):
    """
    Prints all stats with all arguments
    """
    print('Number of Epochs Training will run for ' + str(NumEpochs))
    print('Factor of reduction in training data is ' + str(DivTrain))
    print('Mini Batch Size ' + str(MiniBatchSize))
    print('Number of Training Images ' + str(NumTrainSamples))
    if LatestFile is not None:
        print('Loading latest checkpoint with the name ' + LatestFile)


def TrainOperation(TrainLabels, NumTrainSamples, ImageSize,
                   NumEpochs, MiniBatchSize, SaveCheckPoint, CheckPointPath,
                   DivTrain, LatestFile, TrainSet, TestSet, LogsPath, TrainSet1):
    """
    Inputs: 
    TrainLabels - Labels corresponding to Train/Test
    NumTrainSamples - length(Train)
    ImageSize - Size of the image
    NumEpochs - Number of passes through the Train data
    MiniBatchSize is the size of the MiniBatch
    SaveCheckPoint - Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    CheckPointPath - Path to save checkpoints/model
    DivTrain - Divide the data by this number for Epoch calculation, use if you have a lot of dataor for debugging code
    LatestFile - Latest checkpointfile to continue training
    TrainSet - The training dataset
    LogsPath - Path to save Tensorboard Logs
    
    Outputs:
    Saves Trained network in CheckPointPath and Logs to LogsPath
    train - results of model evaluation on the training set.
    test - results of model evaluation on the test set.
    active_model_name - name of the model trained.
    """
    # Initialize the model
    # model = BasicModel(InputSize= 3, OutputSize= 10)
    # model = ImprovedModel(InputSize= 3, OutputSize= 10)
    model = ResNet(3, 10)
    # model = DenseNet()
    # model = ResNeXT()
    
    # Note the name of the model to include in the title of the associated outputs.
    active_model_name = 'ResNet'
    
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = model.to(device)
    
    Optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3, weight_decay = 1e-4)

    if LatestFile is not None:
        CheckPoint = torch.load(CheckPointPath + LatestFile)
        # Extract only numbers from the name
        StartEpoch = int(''.join(c for c in LatestFile.split('a')[0] if c.isdigit()))
        model.load_state_dict(CheckPoint['model_state_dict'])
        print('Loaded latest checkpoint with the name ' + LatestFile + '....')
    else:
        StartEpoch = 0
        print('New model initialized....')
    
    train = []
    test = []
    train_loader, test_loader = GenerateBatch(TrainSet, TestSet, MiniBatchSize)
    train_loader1, test_loader1 = GenerateBatch(TrainSet1, TestSet, MiniBatchSize)
    
    for Epochs in range(StartEpoch, NumEpochs):
        model.train()
        train_losses = []
        batch_counter = 0
        for Batch in train_loader:
            batch_counter += 1
            LossThisBatch = model.training_step(Batch)
            train_losses.append(LossThisBatch)
            Optimizer.zero_grad()
            LossThisBatch.backward()
            Optimizer.step()
            # Save checkpoint every some SaveCheckPoint's iterations
            if batch_counter % SaveCheckPoint == 0:
                # Save the Model learnt in this epoch
                SaveName =  CheckPointPath + str(Epochs) + 'a' + str(batch_counter) + '_' + active_model_name + '_model.ckpt'
                
                torch.save({'epoch': Epochs,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': Optimizer.state_dict(),
                            'loss': LossThisBatch},
                             SaveName)
                # print('\n' + SaveName + ' Model Saved...')

        # Save model every epoch
        print("Train loss and accuracy")
        model.eval()
        outputs = [model.validation_step(batch) for batch in train_loader1]
        result_train = model.validation_epoch_end(outputs)
        model.epoch_end(Epochs, result_train)
        train.append(result_train)

        print("Test loss and accuracy")
        model.eval()
        outputs = [model.validation_step(batch) for batch in test_loader]
        result_test = model.validation_epoch_end(outputs)
        model.epoch_end(Epochs, result_test)
        test.append(result_test)

        SaveName = CheckPointPath + str(Epochs) + '_' + active_model_name + '_model.ckpt'
        torch.save({'epoch': Epochs,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': Optimizer.state_dict(),
                    'loss': LossThisBatch},
                     SaveName)

        print('\n' + SaveName + ' Model Saved...')

    return train, test, active_model_name


def main():
    """
    Inputs:
    None
    Outputs:
    Runs the Training and testing code based on the Flag
    """

    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--CheckPointPath', default= './Code/Checkpoints/', help='Path to save Checkpoints, Default: ../Checkpoints/')
    Parser.add_argument('--NumEpochs', type= int, default= 25, help='Number of Epochs to Train for, Default:50')
    Parser.add_argument('--DivTrain', type= int, default= 125, help='Factor to reduce Train data by per epoch, Default:1')
    Parser.add_argument('--MiniBatchSize', type= int, default= 120, help='Size of the MiniBatch to use, Default:1')
    Parser.add_argument('--LoadCheckPoint', type= int, default= 0, help='Load Model from latest Checkpoint from CheckPointsPath?, Default:0')
    Parser.add_argument('--LogsPath', default= '.Code/Logs/', help='Path to save Logs for Tensorboard, Default=Logs/')

    transform_train = tf.Compose([tf.RandomCrop(32, padding= 4, padding_mode= 'reflect'),
                                tf.RandomHorizontalFlip(p= 0.5),
                                tf.ToTensor(),
                                tf.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
    
    transform_test = tf.Compose([tf.ToTensor(),
                                tf.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])

    TrainSet = torchvision.datasets.CIFAR10(root= './Dataset/',
                                            train= True,
                                            download= True,
                                            transform= transform_train)
                                    
    TrainSet1 = torchvision.datasets.CIFAR10(root= './Dataset/',
                                             train= True,
                                             download= True,
                                             transform= tf.Compose([tf.ToTensor(),
                                                                   tf.Normalize((0.4914, 0.4822, 0.4465),
                                                                                (0.2023, 0.1994, 0.2010))]))
    
    TestSet = torchvision.datasets.CIFAR10(root= './Dataset/',
                                           train= False,
                                           transform= transform_test)

    Args = Parser.parse_args()
    NumEpochs = Args.NumEpochs
    DivTrain = float(Args.DivTrain)
    MiniBatchSize = Args.MiniBatchSize
    LoadCheckPoint = Args.LoadCheckPoint
    CheckPointPath = Args.CheckPointPath
    LogsPath = Args.LogsPath

    # Create output folder if it doesn't exist.
    if(not (os.path.isdir(outputs_path))):
       os.makedirs(outputs_path)

    # Setup all needed parameters including file reading
    SaveCheckPoint, ImageSize, NumTrainSamples, TrainLabels, NumClasses = SetupAll(CheckPointPath)

    # Find Latest Checkpoint File
    if LoadCheckPoint==1:
        LatestFile = FindLatestModel(CheckPointPath)
    else:
        LatestFile = None
    
    # Pretty print stats
    PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile)

    train, test, active_model_name = TrainOperation(TrainLabels, NumTrainSamples, ImageSize,
                                                    NumEpochs, MiniBatchSize, SaveCheckPoint, CheckPointPath,
                                                    DivTrain, LatestFile, TrainSet, TestSet, LogsPath, TrainSet1)

    # Plotting and saving training accuracies.
    train_accuracies = [x['acc'] for x in train]
    test_accuracies = [x['acc'] for x in test]
    plt.plot(train_accuracies, '-x', label = 'Training Set')
    plt.plot(test_accuracies, '-x', label = 'Test Set')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(ncol=2, loc= "upper left")
    plt.title(active_model_name + ' Accuracy vs. No. of Epochs')
    # plt.show()
    plt.savefig(outputs_path + active_model_name + '_Accuracy_vs_Epoch.png')
    plt.close()

    # Plotting and saving training losses.
    train_losses = [x['loss'] for x in train]
    test_losses = [x['loss'] for x in test]
    plt.plot(train_losses, '-x', label =  'Training Set')
    plt.plot(test_losses, '-x', label = 'Test Set')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.ylim(ymin=0)
    plt.legend(ncol=2, loc= "upper right")
    plt.title(active_model_name + ' Loss vs. No. of Epochs')
    # plt.show()
    plt.savefig(outputs_path + active_model_name + '_Loss_vs_Epoch.png')
    plt.close()


if __name__ == '__main__':
    main()
