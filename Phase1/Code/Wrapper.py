#!/usr/bin/env python3

"""
RBE/CS549 Spring 2025: Computer Vision
Homework 0: Alohomora: Phase 1

Colab file can be found at:
	https://colab.research.google.com/drive/1FUByhYCYAfpl8J9VxMQ1DcfITpY8qgsF

Author(s):
Shilpa Thakur (sthakur@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Instructor(s):
Prof. Nitin J. Sanket (nsanket@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Code adapted from CMSC733 at the University of Maryland, College Park.
"""


import os
import cv2
import math
import matplotlib.pyplot as plt
import imutils
import numpy as np
np.set_printoptions(suppress= True, precision= 3)
import sklearn.cluster

input_image_path = './BSDS500/Images/'
output_image_path = './Code/Outputs/'
sobel_baseline_path = './BSDS500/SobelBaseline/'
canny_baseline_path = './BSDS500/CannyBaseline/'


def generate_filter_DOG(scales, size, orient):
    # Creating an empty filter bank matrix to store all the computed filters.
    filter_bank_DOG = []
    
    # A sobel operator for detecting changes in the horizontal direction.
    gradient_x = np.asarray([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    # A sobel operator for detecting chanes in vertical direction.
    gradient_y = np.asarray([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
    
    for eachScale in scales:
        kernel_gaussian = np.zeros([size, size]) 
        # calculate the range of coordinates for creating a square grid symetric about the centre.
        limit = (size - 1) / 2
        # linearly spaced values from -limit to limit.
        values = np.linspace(- limit, limit, size)

        # meshgrid arrays of x and y coordinates.
        xx, yy = np.meshgrid(values,values)

        # Gaussian function is applied element-wise, scaled for the current std.deviation/eachScale.
        kernel_gaussian = ((0.5) * np.pi * eachScale * eachScale) * np.exp( -(np.square(xx) + np.square(yy)) / ( 2 * np.square(eachScale)) )
    
        
        # sobel_x = cv2.Sobel(kernel_gaussian, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_DEFAULT)
        # sobel_y = cv2.Scharr(kernel_gaussian, cv2.CV_64F, 0, 1)
        
        # filter the Gaussian kernel using gradient filters for extracting the horizontal and vertical features.
        gauss_X = cv2.filter2D(kernel_gaussian, -1, gradient_x)
        gauss_Y = cv2.filter2D(kernel_gaussian, -1, gradient_y)
        
        # generate oriented filters by combining x and y derivatives based on orientation angles.
        for eachOrient in range(orient):
            gaussian_current = (gauss_X * np.cos((eachOrient * 2 * np.pi / orient)) + gauss_Y * np.cos((eachOrient * 2 * np.pi / orient)))
            filter_bank_DOG.append(gaussian_current)
        
        # plotting and saving the DoG filter bank.
        plt.subplots(int(len(filter_bank_DOG) / 5), 5, figsize=(20, 20))
        for filter_index in range(len(filter_bank_DOG)):
            plt.subplot(len(filter_bank_DOG) / 5, 5, filter_index + 1)
            plt.axis('off')
            plt.imshow(filter_bank_DOG[filter_index], cmap='gray')
        
        #plt.show()
        plt.savefig(output_image_path + 'DoG.png')
        plt.close()

    return filter_bank_DOG


def gaussian1d(sigma, mean, x, order):
    mean_x = np.array(x) - mean
    var = sigma ** 2

    gaussian = (1 / np.sqrt(2 * np.pi * var)) * (np.exp(-1 * (mean_x ** 2) / (2 * var)))

    if order == 0:
        g_1d = gaussian
        return g_1d
    elif order == 1:
        g_1d = - gaussian * ((mean_x) / (var))
        return g_1d
    else:
        g_1d = gaussian * (((mean_x ** 2) - var) / (var ** 2))
        return g_1d


def gaussian2d(size, scales):
    var = scales * scales
    shape = (size, size)
    
    n, m = [(i - 1)/2 for i in shape]
    x, y = np.ogrid[- m : m + 1, - n : n + 1]
    g_2d = (1 / np.sqrt(2 * np.pi * var)) * np.exp( -(x * x + y * y) / (2 * var))
    
    return g_2d


def log2d(size, scales):
    var = scales ** 2
    shape = (size, size)
    
    n, m = [(i - 1)/2 for i in shape]
    x, y = np.ogrid[-m : m + 1, - n : n + 1]
    g_log = (1 / np.sqrt(2 * np.pi * var)) * np.exp( -(x * x + y * y) / (2 * var))
    h = g_log * ((x * x + y * y) - var) / (var ** 2)
    
    return h


def generate_filter_LM(filter_size, LM_type):
    # Scales for LM small (LMS) filter bank.
    LMS_scales = np.asarray([1, np.sqrt(2), 2, 2 * np.sqrt(2)])

    # Selecting LM scale based on LM type.
    LM_scales = []
    if LM_type == 0: # LM scales selected for LM small filter bank.
        LM_scales = LMS_scales
    elif LM_type == 1: # LM scales selected for LM large filter bank.
        LM_scales = LMS_scales * np.sqrt(2)
    else: # LM scales selected for LM small filter bank by default.
        LM_scales = LMS_scales

    # Number of LMS scales.
    N_LM_scales = len(LM_scales)

    # First three LMS scales for 1st and 2nd order gaussian derivatives.
    gaussian_derivative_scales = LM_scales[:3]
    # Number of gaussian derivative LMS scales.
    N_gaussian_derivative_scales = len(gaussian_derivative_scales)

    # Number of orientations for gaussian derivative filters.
    N_orientations = 6

    # Elongation factor for the gaussian derivative filters.
    elongation_factor = 3

    # Total number of filters.
    N_filters = (2 * N_gaussian_derivative_scales * N_orientations) + (3 * N_LM_scales)
    
    # Creating an empty filter bank matrix to store all the computed filters.
    filter_bank_LM = np.zeros([filter_size, filter_size, N_filters])

    # Creating a meshgrid with 0 weight at the center.
    index = (filter_size - 1)/2
    [xx, yy] = np.meshgrid(np.arange(- index, index + 1), np.arange(- index, index + 1))
    pts = np.asarray([xx.flatten(), yy.flatten()])

    # Filter indexing variable
    LM_filter_index = 0
    
    # Creating the first order derivative of Gaussian filters.
    for scale in range(N_gaussian_derivative_scales):
        for orientation in range(N_orientations):
            angle = (np.pi * orientation)/N_orientations
            cosine = np.cos(angle)
            sin = np.sin(angle)
            rotpts = np.asarray([[cosine + 0, - sin + 0], [sin + 0, cosine + 0]])
            rotpts = np.dot(rotpts, pts)
            
            gauss_x = gaussian1d(elongation_factor * gaussian_derivative_scales[scale], 0, rotpts[0,...], 0)
            gauss_y = gaussian1d(gaussian_derivative_scales[scale], 0, rotpts[1,...], 1)
            
            filter_bank_LM[:, :, LM_filter_index] = np.reshape(gauss_x * gauss_y, (filter_size, filter_size))
            LM_filter_index = LM_filter_index + 1

    # Creating the second order derivative of Gaussian filters.
    for scale in range(N_gaussian_derivative_scales):
        for orientation in range(N_orientations):
            angle = (np.pi * orientation)/N_orientations
            cosine = np.cos(angle)
            sin = np.sin(angle)

            rotpts = np.asarray([[cosine + 0, - sin + 0], [sin + 0, cosine + 0]])
            rotpts = np.dot(rotpts, pts)
            
            gauss_x = gaussian1d(elongation_factor * gaussian_derivative_scales[scale], 0, rotpts[0,...], 0)
            gauss_y = gaussian1d(gaussian_derivative_scales[scale], 0, rotpts[1,...], 2)
            
            filter_bank_LM[:, :, LM_filter_index] = np.reshape(gauss_x * gauss_y, (filter_size, filter_size))
            LM_filter_index = LM_filter_index + 1

    # Creating the 4 Laplacian of Gaussian filters at LMS scales.
    for i in range(N_LM_scales):
        filter_bank_LM[:, :, LM_filter_index] = log2d(filter_size, LMS_scales[i])
        LM_filter_index = LM_filter_index + 1

    # Creating the 4 Laplacian of Gaussian filters at 3 times the LMS scales.
    for i in range(N_LM_scales):
        filter_bank_LM[:, :, LM_filter_index] = log2d(filter_size, 3 * LMS_scales[i])
        LM_filter_index = LM_filter_index + 1

    # Creating the 4 Gaussian filters at LMS scales.
    for i in range(N_LM_scales):
        filter_bank_LM[:, :, LM_filter_index] = gaussian2d(filter_size, LMS_scales[i])
        LM_filter_index = LM_filter_index + 1

    # Plotting and saving the LM filter bank.
    x, y, r = filter_bank_LM.shape
    plt.subplots(4, 12, figsize=(10, 10))
    for filter_index in range(r):
        plt.subplot(4, 12, filter_index + 1)
        plt.axis('off')
        plt.imshow(filter_bank_LM[:, :, filter_index], cmap='binary')
    #plt.show()
    plt.savefig(output_image_path + 'LM.png')
    plt.close()

    return filter_bank_LM


def generate_filter_gabor(sigma_list, theta, Lambda, psi, gamma, kernels):
    # Creating an empty filter bank matrix to store all the computed filters.
    filter_bank_gabor = []

    for sigma in sigma_list:
        sigma_x = sigma
        sigma_y = float(sigma) / gamma

        nstds = 3
        xmax = max(abs(nstds * sigma_x * np.cos(theta)), abs(nstds * sigma_y * np.sin(theta)))
        xmax = np.ceil(max(1, xmax))
        ymax = max(abs(nstds * sigma_x * np.sin(theta)), abs(nstds * sigma_y * np.cos(theta)))
        ymax = np.ceil(max(1, ymax))
        xmin = -xmax
        ymin = -ymax
        (y, x) = np.meshgrid(np.arange(ymin, ymax + 1), np.arange(xmin, xmax + 1))

        x_theta = x * np.cos(theta) + y * np.sin(theta)
        y_theta = -x * np.sin(theta) + y * np.cos(theta)

        filters = np.exp(- 0.5 * (x_theta ** 2 / sigma_x ** 2 + y_theta ** 2 / sigma_y ** 2)) * np.cos(2 * np.pi / Lambda * x_theta + psi)

        angle = np.linspace(0, 360, kernels)
        for i in range(kernels):
            rotated = imutils.rotate(filters, angle[i])
            filter_bank_gabor.append(rotated)

        # plotting and saving the Gabor filter bank.
        plt.subplots(int(len(filter_bank_gabor) / 5), 5, figsize=(20, 20))
        for filter_index in range(len(filter_bank_gabor)):
            plt.subplot(len(filter_bank_gabor) / 5, 5, filter_index + 1)
            plt.axis('off')
            plt.imshow(filter_bank_gabor[filter_index], cmap='gray')
        #plt.show()
        plt.savefig(output_image_path + 'Gabor.png')
        plt.close()
            
    return filter_bank_gabor


def generate_texon(input_image_list, filter_bank, flag):
    image_list_texton = np.array(input_image_list)
    
    if flag == 0 or flag == 2:
         filters = len(filter_bank)
    else:
        x, y, filters = filter_bank.shape
    for eachFilter in range(filters):
        if flag == 0 or flag == 2:
            filtered = cv2.filter2D(input_image_list, -1, filter_bank[eachFilter])
        else:
            filtered = cv2.filter2D(input_image_list, -1, filter_bank[:, :, eachFilter])
        image_list_texton = np.dstack((image_list_texton, filtered))
        
    return image_list_texton


def texon_map(k, image, dog, lm, gabor):
    r, g, b = image.shape
    
    for i in range(3):
        if i == 0:
            # print("DOG")
            dog_tMap = generate_texon(image, dog, i)
        elif i == 1:
            # print("LM")
            lm_tMap = generate_texon(image, lm, i)
        else:
            # print("GB")
            gabor_tMap = generate_texon(image, gabor, i)
    
    final_texton = np.dstack((dog_tMap[:, :, 1:], lm_tMap[:, :, 1:], gabor_tMap[:, :, 1:]))
    x, y, z = final_texton.shape
    final_texton = final_texton.reshape((r * g), z)
    kmeans = sklearn.cluster.KMeans(n_clusters = k, random_state = 2)
    kmeans.fit(final_texton)
    labels = kmeans.predict(final_texton)
    labels = labels.reshape([x, y])
    plt.imshow(labels)
    
    return labels


def brightnessMap(k, image):
    r, g, b = image.shape
    
    final_brightness = image.reshape((r * g), b)
    
    kmeans = sklearn.cluster.KMeans(n_clusters = k, random_state = 2)
    kmeans.fit(final_brightness)
    labels = kmeans.predict(final_brightness)
    labels = labels.reshape([r, g])
    plt.imshow(labels)
    
    return labels 


def colorMap(k, image):
    r, g, b = image.shape
    
    final_color = image.reshape((r * g), b)
    
    kmeans = sklearn.cluster.KMeans(n_clusters = k, random_state = 2)
    kmeans.fit(final_color)
    labels = kmeans.predict(final_color)
    labels = labels.reshape([r, g])
    plt.imshow(labels)
    
    return labels


def generate_filter_HD(scales, orient):
    # Creating an empty filter bank matrix to store all the computed filters.
    filter_bank_HD = []
    
    for radius in scales:
        filter_bank_HD_pairs = []
        temp = []
        for orientation in range(orient):
            angle = orientation * 360 / orient
            size = 2 * radius + 1
            filter_hd = np.zeros([size, size])
            for i in range(radius):
                for j in range(size):
                    r = np.square(i - radius) + np.square(j - radius)
                    if r <= np.square(radius):
                        filter_hd[i,j] = 1
            filter_hd = imutils.rotate(filter_hd, angle)
            filter_hd[filter_hd<=0.5] = 0
            filter_hd[filter_hd>0.5] = 1
            temp.append(filter_hd)

        for i in range(int(orient / 2)):
            filter_bank_HD_pairs.append(temp[i])
            filter_bank_HD_pairs.append(temp[i + int((orient) / 2)])

        filter_bank_HD = filter_bank_HD + filter_bank_HD_pairs

        # Plotting and saving the filter bank.
        plt.subplots(math.ceil(len(filter_bank_HD) / 5), 5, figsize=(20, 20))
        for filter_index in range(len(filter_bank_HD)):
            plt.subplot(math.ceil(len(filter_bank_HD) / 4), 4, filter_index + 1)
            plt.axis('off')
            plt.imshow(filter_bank_HD[filter_index], cmap='gray')
        #plt.show()
        plt.savefig(output_image_path + 'HDMasks.png')
        plt.close()
    
    return filter_bank_HD


def chi2Gradient(image, chi_bins, hdBank):
    copy = image
    g = []
    h = []
    bank_length = len(hdBank) / 2
    for bl in range(int(bank_length)):
        chi_sqr_dist = image * 0
        mask_1 = hdBank[2 * bl]
        mask_2 = hdBank[2 * bl + 1]
        for eachBin in range(chi_bins):
            mask_image = np.ma.MaskedArray(image, image == eachBin)
            mask_image = mask_image.mask.astype(np.int64)
            g = cv2.filter2D(mask_image, -1, mask_1)
            h = cv2.filter2D(mask_image, -1, mask_2)
            chi_sqr_dist = chi_sqr_dist + ((g - h) ** 2 / (g + h + np.exp(-7)))
            
        copy = np.dstack((copy, chi_sqr_dist / 2))
    t_grad = np.mean(copy, axis = 2)
    
    return t_grad


def load_images(source_path):
    # create a list of all the image files in the given source path
    file_list = [file for file in os.listdir(source_path) if os.path.isfile(os.path.join(source_path, file))]
    
    #sort the list of files alphanumerically
    file_list = sorted(file_list, key=lambda x: int(x.split('.')[0]))
    
    # List to store all the input images.
    RGBimage_list = []
    
    #Reading all the images in the source folder and saving a list of their RGB matrix.
    for file in file_list:
        # print(source_path + file)
        RGBimage = cv2.imread(source_path + file)
        if RGBimage is not None:
            RGBimage_list.append(RGBimage)
        else:
            print("Couldn't load the image :( ", file)
    
    return RGBimage_list


def main():
    """ 
    Generate Difference of Gaussian Filter Bank: (DoG)
    Display all the filters in this filter bank and save image as DoG.png,
    use command "cv2.imwrite(...)"
    """
    print("\nGenerating DOG Bank")
    filter_bank_DOG = generate_filter_DOG([4, 7, 10], 49, 15)


    """
    Generate Leung-Malik Filter Bank: (LM)
    Display all the filters in this filter bank and save image as LM.png,
    use command "cv2.imwrite(...)"
    """
    print("\nGenerating LM Bank")
    filter_bank_LM = generate_filter_LM(49, 0)


    """
    Generate Gabor Filter Bank: (Gabor)
    Display all the filters in this filter bank and save image as Gabor.png,
    use command "cv2.imwrite(...)"
    """
    print("\nGenerating GABOR Bank")
    filter_bank_GAB = generate_filter_gabor([9, 16, 25], 0.25, 1, 1, 1, 15)


    """
    Generate Half-disk masks
    Display all the Half-disk masks and save image as HDMasks.png,
    use command "cv2.imwrite(...)"
    """
    print("\nGenerating Half Disk Masks")
    filter_bank_HD = generate_filter_HD([5, 7, 16], 16)


    # Loading all input images.
    print("\nLoading all input images")
    input_image_list = load_images(input_image_path)
    print(len(input_image_list))

    # Displaying all images.
    # print("\nShowing all input images")
    # for p, image in enumerate(all_images):
    #     cv2.imshow('image', all_images[p])
    #     cv2.waitKey(0)
    # cv2.destroyAllWindows()

    for i, image in enumerate(input_image_list):

        """
        Generate Texton Map
        Filter image using oriented gaussian filter bank
        """
        """
        Generate texture ID's using K-means clustering
        Display texton map and save image as TextonMap_ImageName.png,
        use command "cv2.imwrite('...)"
        """
        texton_map = texon_map(64, input_image_list[i], filter_bank_DOG, filter_bank_LM, filter_bank_GAB)
        print("\nSaving Texton Map Output")
        plt.imsave(output_image_path + 'TextonMap_' + str(i + 1) +'.png', texton_map)


        """
        Generate Texton Gradient (Tg)
        Perform Chi-square calculation on Texton Map
        Display Tg and save image as Tg_ImageName.png,
        use command "cv2.imwrite(...)"
        """
        T_gradient = chi2Gradient(texton_map, 64, filter_bank_HD)
        print("\nSaving Texton Gradient Output")
        plt.imsave(output_image_path + 'Tg_' + str(i + 1) +'.png', T_gradient)


        """
        Generate Brightness Map
        Perform brightness binning 
        """
        b_1 = brightnessMap(16, input_image_list[i])
        print("\nSaving Brightness Map Output")
        plt.imsave(output_image_path + 'brightness_map_' + str(i + 1) +'.png', b_1, cmap='binary')


        """
        Generate Brightness Gradient (Bg)
        Perform Chi-square calculation on Brightness Map
        Display Bg and save image as Bg_ImageName.png,
        use command "cv2.imwrite(...)"
        """
        print("\nSaving Brightness Gradient Output")
        B_gradient = chi2Gradient(b_1, 16, filter_bank_HD)
        print("\nSaving Brightness Gradient Output")
        plt.imsave(output_image_path + 'Bg_' + str(i + 1) +'.png', B_gradient, cmap='binary')


        """
        Generate Color Map
        Perform color binning or clustering
        """
        c_1 = colorMap(16, input_image_list[i])
        print("\nSaving Color Map Output")
        plt.imsave(output_image_path + 'color_map_' + str(i + 1) +'.png', c_1)


        """
        Generate Color Gradient (Cg)
        Perform Chi-square calculation on Color Map
        Display Cg and save image as Cg_ImageName.png,
        use command "cv2.imwrite(...)"
        """
        C_gradient = chi2Gradient(c_1, 16, filter_bank_HD)
        print("\nSaving Color Gradient Output")
        plt.imsave(output_image_path + 'Cg_' + str(i + 1) +'.png', C_gradient)


        """
        Read Sobel Baseline
        use command "cv2.imread(...)"
        """
        sobelPb = cv2.imread(sobel_baseline_path + str(i + 1) +'.png', 0)


        """
        Read Canny Baseline
        use command "cv2.imread(...)"
        """
        cannyPb = cv2.imread(canny_baseline_path + str(i + 1) +'.png', 0)


        """
        Combine responses to get pb-lite output
        Display PbLite and save image as PbLite_ImageName.png
        use command "cv2.imwrite(...)"
        """
        pb = (T_gradient + B_gradient + C_gradient) / 3
        pblite_out = np.multiply(pb, (0.9 * sobelPb + 0.1 * cannyPb))
        print("\nSaving Pb-Lite Output")
        plt.imsave(output_image_path + 'PbLite_' + str(i + 1) + '.png', pblite_out)


if __name__ == '__main__':
    main()
