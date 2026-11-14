<!--
Compile :
    pandoc -f markdown notes/sample_notes.md - -filter pandoc-crossref -t latex -o notes.p

Notes:
    1. http://lierdakil.github.io/pandoc-crossref/

To Do :
    1. Add \bcancelto from https://tex.stackexchange.com/a/218430/84495
    2. checkmarks https://tex.stackexchange.com/a/132785/84495
-->


<!--
    YAML section
-->
---
title: These are the notes reading Deep_Learning_with_PyTorch_by_Stevens.pdf
author: Ali Snedden
date: 2026-02-19
abstract: These are my notes reading Deep_Learning_with_PyTorch_by_Stevens.pdf

...
---
header-includes:
  - \hypersetup{colorlinks=true,
            urlcolor=blue,
            pdfborderstyle={/S/U/W 1}}
    \usepackage{physics}
    \usepackage{cancel}
    \usepackage{amssymb}
---
\definecolor{codegray}{gray}{0.9}
\newcommand{\code}[1]{\colorbox{codegray}{\texttt{#1}}}

\maketitle
\tableofcontents
\pagebreak



Chapter 1 : Introducing deep learning and the Pytorch Library
=============================================
1. Intro
    a) 'Artificial intelligence'
        #. Not 'thinking' in the human sense of the word
        #. Is a general class of algorithms that are able to approximate complicated,
           non-linear processe
#. 1.1 - Deep learning revolution
    a) Deep learning is a general class of algorithms that are able to approximate
       complicated, nonlinear processes very, very effectively,
    #) Most ML relied heavily on feature engineering.
        #. Transform the data to facilitate downstream algorithm
        #. Consider digit recognition ex
            * Maybe make a set of filters to estimate edge count and direction and 
              then predict digit.
            * Maybe consider holes, loops, etc
        #. Maybe adjust filters as training proceeds
    #) Deep Learning (DL) finds representations automatically from raw data
        #. Often better than the handcrafted data
        #. Requirements
            * Way to ingest data we have at hand
            * Define the DL machine
            * Automated way (i.e. training) to obtain useful representations and
              make machine produce desired outputs
    #) Fig 1.1 : (see \ref{fig1.1})
        #. Illustrates feature engineering vs. DL and its advantages
        #. Traditionally
            * data scientist hand-crafted engineered features
        #. Deep learning
            * feed in the raw data and it extracts hierarchical features automatically
        #. ![Fig 1.1 - handcrafted features vs increased data reqs\label{fig1.1}](figs/fig_1.1.png)
#. 1.2 - Pytorch for deep learning
#. 1.3 - Why PyTorch?
    a) Pythonic, ubiquitous, allows GPU use
    #) Flexible, allows complex implementation of ideas w/o unneccessary complexity
       from the library.
#. 1.3.1 - The Deep Learning Competitive landscape
    a) Before pytorch's first release
        #. Theono / TensorFlow (TF) were the premiere low-level libs with user
           defined computational graph
        #. Lasagne / Keras were high-level wrappers around Theono, TF and CNTK as well
        #. Caffe, CHainer, DyNet, Torch all had their own niches
    #) W/in 2 years, the community consolidated behind PyTorch or TF
        #. Theono ceased active dev
        #. TF
            * consumed Keras
            * Added Pytorch-like "eager mode"
        #. JAX, by google, became the Numpy-like equivalent for FPUs
        #. Pytorch
            * Consumed Caffe2 for backend
            * Replaced most low-level code reused from Lua-based Torch project
            * Added support for ONNX, vendor-neutral model description and exchange
              format
            * Added delayed-execution 'graph mode' runtime called TorchScript
            * Replaced CNTK and Chainer as framework of choice for respective
              corporate sponsors
    #) TF is more industry-wide community, PyTorch used by academia / teaching
#. 1.4 - Overview of how PyTorch supports deep learning projects
    a) 2 Core features
        #. Provides Tensor data structure
        #. Provides ability of tracking operations done on Tensors and track their 
           derivatives
            * 'autograd' engine under the hood
    #) torch.nn
        #. Core of pytorch, provides
            * NN layers, fully connected layers, convolutional layers,
              activation functions and loss functions
        #. Still Needs -
            * training 
            * optimizer
    #) ![Fig 1.2\label{fig1.2}](figs/fig_1.2.png) : Basic, high-level structure of a pytorch project...
        #. From left to right...
        #. Dataset (torch.utils.data)
            * Bridge from Data Source -> Tensor
            * Can parallelize and assemble data into batches
        #. Training model
            * Inputs untrained model and batch tensors
            * Outputs trained model
            * Evaluates based off of loss function (provided in torch.nn)
            * optimizer (torch.optim) to change model weights after calculating
              loss function
            * Can use torch.nn.parallel.DistributedDataParallel and torch.distributed
        #. Trained model deployed in production
#. 1.5 - Hardware and software requirements
    a) MacOS binaries don't include anything CUDA enabled b/c macs don't have CUDA
       enabled GPUs


Chapter 2 : Pre-trained Methods
=============================================
1. Intro
#. 2.1 A pretrained network that recognizes the subject of an image
    a) Working with ImageNet and Wordnet
        #. http://imagenet.stanford.edu
        #. http://wordnet.princeton.edu
    #) ImageNet Large Scale Visual Recognition Challeng
        #. Competition started in 2010
        #. 1.2million images
    #) Each file is an RGB image w/ h x w and 3 color channels
    #) Output is a 1000 element tensor corresponding with the 1000 possible class 
       values
        #. See ![Fig 2.2 : The inference process \label{fig2.2}](figs/fig_2.2.png) 
#. 2.1.1 Obtaining a pretrained network for image recognition
    a) Download model
        #. [TOrch Vision](https://github.com/pytorch/vision)
        #. [AlexNet](http://mng.bz/lo6z)
        #. [ResNet](https://arxiv.org/pdf/1512.03385.pdf)
        #. [Inception 3](https://arxiv.org/pdf/1512.00567.pdf)
    #) AlexNet
        #. Won ILSVRC in 2012 w/ an error rate of 15.4%, 2nd place was 26.2%
    #) Fig 2.3 : The AlexNet architecture
        #. 
#. 2.1.2 AlexNet
    #) Won ILSVRC in 2012 w/ an error rate of 15.4%, 2nd place was 26.2%
    #) Fig 2.3 : The AlexNet architecture
        #. ![Fig 2.3 - handcrafted features vs increased data reqs\label{fig2.3}](figs/fig_2.3.png)
        #. Think of it as a 'filter', takes images in and transforms them to out
           images
    #) Initialize
        ```
        alexnet = models.AlexNet()
        # Run forward pass, assuming right type and dim
        output = alexnet(input)
        ```
    #) As is, the weights aren't useful b/c untrained.
        #. Need to train or load previous trained model
    #) `models` module
        #. Uppercase names correspond to classes that implement popular architectures
        #. Lowercase names are functions to instantiate models w/ predefined numbers
           of layers and units.

#. 2.1.3 ResNet
    a) Resnet is a 101 layers convolutional NN.
    #) Used trick, previously thought you couldn't get good accuracy with that many
       layers
    #) Instantiate
        ```
        from torchvision import models
        resnet = models.resnet101(pretrained=True)
        ```
    #) 44.5 million params

#. 2.1.4 Ready, set, almost  run
    a) Print out resnet
        ```
        resnet
        ```
    #) Outputs modules, a.k.a. 'layers'
    #) torchvision comes with preprocessing tools to resize and rescale colors
        ```
        from torchvision import transforms
        preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
        )])
        ```
    #) Test with an image
        ```
        from PIL import Image
        # Can't read Apple's HEIC format
        # Doesn't handle pngs well (maybe 4 color channels?). Converted from png to jpg and
        # works
        img = Image.open("/Users/asnedden/Downloads/two_people_on_tractor.png")
        img.show() # illustrates image
        # preprocess from function above
        img_t = preprocess(img)     # returns tensor
        
        # RUN!
        import torch
        batch_t = torch.unsqueeze(img_t, 0)
        
        # necessary initialization step 
        resnet.eval()
        
        batch_t = torch.unsqueeze(img_t, 0)
        out = resnet(batch_t)
        ```
#. 2.1.5 Run!
    a) Find best match
        ```
        out.shape # this is 1col x 1000rows
        # Extract labels, downloaded from github
        with open('data/p1ch2/imagenet_classes.txt') as f:
           labels = [line.strip() for line in f.readlines()]
        # Get the label with max value from out
        _, index = torch.max(out, 1)
        percentage = torch.nn.functional.softmax(out, dim=1)[0] * 100
        labels[index]   # 'tractor'
        labels[index[0]], percentage[index[0]].item()
        # WIN
        ```
    #) Get the next best matches
        ```
        _, indices = torch.sort(out, descending=True)
        [(labels[idx], percentage[idx].item()) for idx in indices[0][:5]]
        # Returns all farm related equipment
#. 2.2 - A pretrained model that fakes it until it makes 
    a) Say we want to pass art forgeries
        #. We don't know how to paint
        #. Need feedback from artists, but how to if we took to to an auction house
           we'd get kicked out w/o any feedback
        #. Enter GAN game
#. 2.2.1 - The GAN game
    a) E.g. one NN is the 'fake painter' otehr is the 'art historian'
    #) Jargon
        #. GAN = Generative Adversarial Network
            * Generative  = something is being created, i.e. fake masterpieces
            * Adversarial = two networks competing to outsmart each other
            * Network     = duh
        #. generator = AI painter
        #. discriminator = amoral art inspector
    #) ![Fig 2.5 - Concept of a GAN game \label{fig2.5}](figs/fig_2.5.png)
        #. It is an iterative process where the discriminator's feedback is used
           to adjust the generator's generated images
        #. Note who 'wins' isn't relevant, it is just how they are training 
        #. Not often used, but can generate amazing results, when it works.
#. 2.2.2 - CycleGAN
    a) Process of turning images from one domain to another 
    #) ![Fig 2.6 - \label{fig2.6}](figs/fig_2.6.png)
        #. Two generators, two discriminators
    #) QUESTION : I don't fully understand how this works
#. 2.2.3 - A network that turns horses into zebras
    a) CycleGAN trained on horse and zebra images extracted from ImageNet dataset
    #) Try yourself
        ```
        from three_cyclegan import ResNetGenerator
        model_path = 'data/p1ch2/horse2zebra_0.4.0.pth'
        model_data = torch.load(model_path)
        netG.load_state_dict(model_data)
        netG = ResNetGenerator()
        # Put it evaluation mode
        netG.eval()     # Takes horse image, turns into zebra
        # This takes 
        from PIL import Image
        from torchvision import transforms
        # This makes sure the input to netG is correct format
        preprocess = transforms.Compose([transforms.Resize(256),
                                        transforms.ToTensor()])
        img = Image.open("/Users/asnedden/Downloads/two_people_on_tractor.jpg")
        img_t = preprocess(img)
        batch_t = torch.unsqueeze(img_t, 0)

        # Evaluate
        batch_out = netG(batch_t)

        # Convert back to image
        out_t = (batch_out.data.squeeze() + 1.0) / 2.0
        out_img = transforms.ToPILImage()(out_t)
        # out_img.save('../data/p1ch2/zebra.jpg')
        out_img
        ```
#. 2.3 - A pretrained network that describes scenes
    a) ![Fig 2.9 - \label{fig2.6}](figs/fig_2.6.png)
        #. Captioning model.  Trained on model of captioned images
        #. First half finds descriptive words
        #. Second half uses recurrent method w/ multiple forward passes to make an
           intelligeable sentence.
#. 2.3.1 - NeuralTalk
    a) It could describe the created image of the rider on the zebra (from 2.2.3)
       with spurious zebra stripes
        #. It would label as 
#. 2.4 - Torch Hub
    a) Can publish model on Github w/ or w/o pretrained weights and exposed through
       interface PyTorch understands
        #. Need `hubconf.py` : 
            ```   
            dependencies = ['torch', 'math']
            def some_entry_fn(*args, **kwargs):
                model = build_some_model(*args, **kwargs)
                return model

            def another_entry_fn(*args, **kwargs):
                model = build_another_model(*args, **kwargs)
                return model
            ```   
#. 2.5 - Conclusion
    a) It was fun!


Chapter 3 : It starts with a tensor
=============================================
#. 3.1 - The world as floating-point numbers
    a) Must encode real-world data into floats
        #. ![Fig 3.1 : Deep neural network learns how to transform intpu into an output representation\label{fig3.1}](figs/fig_3.1.png) 
    #) Need solid understanding of how pytorch handles and stores data
    #) Tensor
        #. Not the traditional mathematical form of 'tensor' with notion of spaces
           reference systems and transformations.
            * Do not apply here
        #. Just an 'N' dimensional vector
    #) ![Fig 3.2 : Tensors are the building blocks for representing data in PyTorch\label{fig3.2}](figs/fig_3.2.png) 
    #) Numpy is a competitor to pytorch in the multi-dimensional vector business
#. 3.2 - Tensors: Multidimensional arrays
#. 3.2.2 - Constructing our first tensors
    ```
    import torch
    tensor([1., 1., 1., 1.])
    ```
#. 3.2.3 - The essence of tensors
    a) ![Fig 3.3 : Python object vs. tensor\label{fig3.2}](figs/fig_3.2.png) 
        #. Python list, scattered in RAM
        #. Tensor / Array = contiguous memory
    #) Can convert Python list to a tensor, a la
        ```
        points = torch.tensor([4.0, 1.0, 5.0, 3.0, 2.0, 1.0])
        points.shape
        ```
#. 3.3 - Indexing tensors
    a) Similar syntax as numpy
#. 3.4 - Named tensors
    #) Basically like pandas column names, illustrated by the incredible 
       diverstiy displayed by how BW images are handled, e.g.
        ```
        img_t = torch.randn(3, 5, 5) # shape [channels, rows, columns]
        weights = torch.tensor([0.2126, 0.7152, 0.0722])
        # Now name
        weights_named = torch.tensor([0.2126, 0.7152, 0.0722], names=['channels'])
        img_named = img_t.refine_names(..., 'channels', 'rows', 'columns')

        >>> img_named.shape, img_named.names
        (torch.Size([3, 5, 5]), ('channels', 'rows', 'columns'))
        >>> weights_named.shape, weights_named.names
        (torch.Size([3]), ('channels',))

        # weights_named and img_named are mis-aligned, lets fix it via :
        >>> weights_aligned = weights_named.align_as(img_named)
        >>> weights_aligned
        tensor([[[0.2126]],
        
                [[0.7152]],
        
                [[0.0722]]], names=('channels', 'rows', 'columns'))
        >>> weights_aligned.shape
        torch.Size([3, 1, 1])
        ```
    #) Pytorch uses [Einstein notation](https://rockt.ai/2018/04/30/einsum)
        #. Reading that page
            * QUESTION : Why does first eqn use $c_{j}$ instead of $\textbf{C_{ij}}$? 
        #. Follows typical index-contraction we remember from physics
        #. Implemented via : 
            ```
            numpy.einsum(equation, operands)
            torch.einsum(equation, operands)
            tf.einsum(equation, operands)
            ```
        #. Example : First equation 
            * Latex version 
                $$
                c_{j} \sum_{i} \sum_{k} A_{ik} B_{kj}
                $$
            * torch version
                ```
                c_j = torch.einsum("ik,kj->j", [A, B])
                ```
        #. Tangible example of taking a transpose
            ```
            >>> A = torch.randn(2,3)
            >>> A
            tensor([[-0.8336, -1.3203, -0.5381],
                    [ 0.1549, -0.6943, -0.7840]])
            >>> torch.einsum("ij->ji", A)
            tensor([[-0.8336,  0.1549],
                    [-1.3203, -0.6943],
                    [-0.5381, -0.7840]])
            ```
        #. Tangible example of index contraction
            ```
            >>> A = torch.tensor([[1,2],[3,4]])
            >>> A
            tensor([[1, 2],
                    [3, 4]])
            >>> B = torch.tensor([[1,2],[3,4],[5,6]])
            >>> B
            tensor([[1, 2],
                    [3, 4],
                    [5, 6]])
            >>> torch.einsum("ij,kj->ik",[A,B])
            tensor([[ 5, 11, 17],
                    [11, 25, 39]])
            ```
    #) Pytorch uses [Einstein notation](https://rockt.ai/2018/04/30/einsum)
    #) Given that this is experimental, why are you wasting my time?
#. 3.5 - Tensor element types
    a) What to store in Tensor?
        #. Numeric types are objects, fine for small things, bad in bulk.
        #. List in python are meant for sequential collections of objects. Bad
           in terms of memory organization
        #. Python interpreter is slow compared to compiled code
        #. Tensor must have the same type and are low level C value types.
#. 3.5.1 - Specifying the numeric type with dtype
    a) Similar to numpy
#. 3.5.2 - A dtype for every occasion
#. 3.5.3 - Managing a tensor's dtype attribute
    a) Get `dtype` via `tensor.dtype`
    #) Can cast to new dtype a la `tensor.to(dtype=torch.double)`
#. 3.6 - Tensor API
    a) Offers operations similar to numpy, no surprise
#. 3.7 - Tensors : Scenic views of storage
    a) Low level object is torch.Storage
        #. 1D object
#. 3.7.1 - Indexing into storage
#. 3.7.2 - Modifying store values : In-place operations
    a) Why are they bothering us with all this low-level detail?
    #) Trailing underscore means that operation is done in place
        ```
        a = torch.ones(3, 2)
        a.zero)+_()
        ```
#. 3.8 - Tensor metadata : Size, offset, and stride
    a) Basically, this is the info you'd need to store multidimensional matrices
       in memory
        #. size = number of elements
        #. stride = how to skip to next 'row' in matrix.
        #. offset = i.e. index to beginning of data (almost like a pointer)
        #. See : ![Fig 3.5 : Relationship between tensor metadata\label{fig3.5}](figs/fig_3.5.png) 
#. 3.8.1 - Views of another tensor’s storage
    a) Taking transpose is just changing stride and such, no reallocation of mem
#. 3.8.2 - 
    #) See : ![Fig 3.6 : Relationship between tensor metadata\label{fig3.6}](figs/fig_3.6.png) 
#. 3.8.3 - Transposing in higher dimensions
#. 3.8.4 - Contiguous tensors
        ```
        >>> points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
        >>> points_t = points.t()
        >>> points_t
        tensor([[4., 5., 2.],
                [1., 3., 1.]])
        >>> points_t.storage()
        4.0
        1.0
        5.0
        3.0
        2.0
        1.0
        >>> points_t.stride()
        (1, 2)
        >>> points_t_cont = points_t.contiguous()
        >>> points_t_cont
        tensor([[4., 5., 2.],
                [1., 3., 1.]])
        >>> points_t_cont.stride()
        (3, 1)
        >>> points_t_cont.storage()
        # Out[46]:
        4.0
        5.0
        2.0
        1.0
        3.0
        1.0
        [torch.FloatStorage of size 6]
        ```
    #) Notice that the memory has been shuffled
    #) See : ![Fig 3.7 : Relationship between tensor's offset, size and stride\label{fig3.7}](figs/fig_3.7.png) 
#. 3.9 - Moving tensors to the GPU
    a) e.g. 
        ```
        # 
        points_gpu = points.to(device='cuda')
        # Specify a specific GPU
        points_gpu = points.to(device='cuda:0')
        # Have to move data back to cpu
        points_cpu = points_gpu.to(device='cpu')
        ```
#. 3.10 - Numpy interoperability
    a) e.g.
        ```
        points = torch.from_numpy(points_np)
        ```
    #) Note pytorch prefers 32bit floating point numbers, while numpy is 64bit.
        #. Handle accordingly
    #) pytorch and numpy have same underlying data structure, so conversion costs
       nothing
#. 3.11 - Generalized tensors are tensors, too
    a) Basically, if someone has a data structure that meets the torch tensor API
       it is a 'tensor'
        #. Many implementations
#. 3.12 - Serializing tensors
    a) Uses 'pickle' under the hood
    #) e.g.
        ```
        # Saving
        torch.save(points, 'somefile.t')
        # Loading
        points - torch.load('somefile.t')
        ```
#. 3.12.1 - Serializing to HDF5 with h5py


Chapter 4 : Real-world data representation using tensors
=============================================
1. 4.0
    a) Q : How do we represent a piece of data into a tensor?
    #) A : We'll learn here. Some manipulation will be required

#. 4.1 - Working with images
    a) Image is a collection of scalars arranged in a regular grid.
        #. Can be RGB, grey scale or other
        #. Consumer is 8bit, medical images are 12 or 16bit

#. 4.1.1 - Adding Color channels

#. 4.1.2 - Loading an image file
    a) Use imageio lib, could use torchvision instead
        ```
        >>> import imageio
        # imageio.imread is deprecated
        >>> img_arr = imageio.v3.imread("/Users/asnedden/Downloads/two_people_on_tractor.png")
        >>> img_arr.shape
        (2076, 1556, 4)
        ```

#. 4.1.3 - Changing the layout
    a) Reshaping tensor via permute
        ```
        >>> import torch
        >>> img = torch.from_numpy(img_arr)
        >>> img.shape
        torch.Size([2076, 1556, 4])
        >>> out = img.permute(2, 0, 1)
        # No copy created, just refs same underlying data
        >>> out.shape
        torch.Size([4, 2076, 1556])
        ```

    #) Load multiple images into tensor
        ```
        batch_size = 3
        # N x C x H x W
        #   --> N = number of images
        #   --> C = colors
        batch = torch.zeros(batch_size, 3, 256, 256, dtype=torch.uint8)
        ```

    #) Try w/ real data
        ```
        import os; import torch; import imageio

        data_dir = 'data/p1ch4/image-cats'
        filenames = [name for name in os.listdir(data_dir) if os.path.splitext(name)[-1] == '.png']

        for i, filename in enumerate(filenames):
            img_arr = imageio.imread(os.path.join(data_dir, filename))
            img_t = torch.from_numpy(img_arr)
            img_t = img_t.permute(2, 0, 1)
            # Keep only 3 channels. Sometimes images have a 'transparency' channel
            img_t = img_t[:3]
            batch[i] = img_t
        ```
        
#. 4.1.4 - Normalizing the data
    a) NN work better when data values range from [0,1] or [-1,1]
    #) Could just divide by 255
        ```
        batch = batch.float()
        batch /= 255.0
        ```
    #) Normalize, center and make unit std
        ```
        n_channels = batch.shape[1]
        for c in range(n_channels):
            mean = torch.mean(batch[:, c])
            std = torch.std(batch[:, c])
            batch[:, c] = (batch[:, c] - mean) / std
        ```
    #) QUESTION : should the std and mean be over the whole data set or over
                  specific images?

#. 4.2 - 3D images: Volumetric Data
    a) CT Images
        #. Gray scale, so color dimension is ignored
        #. 5D tensor : N x C x D x H x W
            * N - number of images
            * C - color, 1, grayscale
            * D - depth, i.e. z
            * H - height
            * W - width

#. 4.2.1 - Loading a specialized format
    a) Example of 5D data
        ```
        import torch
        import imageio
        
        data_dir = 'data/p1ch4/volumetric-dicom/2-LUNG 3.0  B70f-04083'
        vol_arr = imageio.volread(data_dir, 'DICOM')
        vol_arr.shape
        
        vol = torch.from_numpy(vol_arr).float()
        # Add extra dimension so torch expects it
        vol = torch.unsqueeze(vol, 0)
        ```

#. 4.3 - Representing tabular data
    a) Simplest data is either table or csv, without any inherent ordering (i.e. not
       time series

#. 4.3.1 - Using a real-world dataset
    a) See : public available data sets :
        #. https://github.com/caesar0301/awesome-public-datasets.
    #) Wine Quality 
        #. data/4.1.3_wine_quality.csv
        #. Downloaded from https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv
        #. Variables
            * fixed acidity
            * volatile acidity
            * citric acid
            * residual sugar
            * chlorides
            * free sulfur dioxide
            * total sulfur dioxide
            * density
            * pH
            * sulphates
            * alcohol
            * quality
#. 4.3.2 - Using a real-world dataset
    ```
    import torch
    import pandas as pd
    # Convert to torch tensor
    df = pd.read_csv('data/4.1.3_wine_quality.csv', sep=';')
    wineq = torch.from_numpy(df.values)
    print(wineq.shape, wineq.dtype)
    ```
    a) Continuous, ordinal and categorical variables
        #. continuous = floats, just as you'd expect
        #. ordinal = integers, relative sizes matter (e.g. small, medium, large)
        #. categorical = integers, no relative size implied
    
#. 4.3.3 - Representing scores
    a) For wine data, keep score as continuous variable. Keep it as a real number
    #) Hold back the 'score' variable since that is what we'll be predicting
    ```
    # Drop quality, b/c that is our dependent variable we want to predict
    data=wineq[:,:-1]
    data, data.shape

    # Grab dependent variable we want to predict
    target = wineq[:, -1].long()        # 64bit int needed later by scatter()
    target, target.shape
    ```
    
#. 4.3.4 - One-hot encoding
    a) Appropriate for purely categorical variables
        #. For 10 categories, the vector might look like :
            ```
            v = (1,0,0,...,0)
            ```
        #. Only one value is non-zero.
        #. No implied distance or ordering
    #) Use scatter_() to create one-hot encoding
        ```
        target.max()        # tensor(9)
        target.min()        # tensor(3)

        # 10 possible values for dependent variable we want to predict
        target_onehot = torch.zeros(target.shape[0], 10)
        
        # Modified in place
        # Positionally populate with '1' for each int value in target
        #   --> Really wants 64bit ints
        #   --> Just maps int, to INDEX in array, so '6' get mapped to index 6
        target_onehot.scatter_(1, target.unsqueeze(1), 1.0)
        ```
    #) Note '_' in scatter_() denotes modifying in place
    #) Note that the first 4 columns (0 indexed) will not
    #) unsqueeze adds 'extra' dummy dimension b/c target_onehot has two dims


#. 4.3.5 - When to categorize
    a) ![Fig 4.4 - how to treat columns with continuous, ordinal and categorical data\label{fig4.4}](figs/fig_4.4.png)
        #. Gives relevant logic.
    #) Find mean and stdev
        ```
        # Mean over 11 chemical categories
        >> data_mean = torch.mean(data, dim=0)
        >> data_mean 
        tensor([23.3296, 15.3521, 14.3205,  ..., 14.8194, 14.0655, 13.0709], 
               dtype=torch.float64)

        >>> data_var = torch.var(data, dim=0)
        >>> data_var
        tensor([7.1211e-01, 1.0160e-02, 1.4646e-02, 2.5726e+01, 4.7733e-04, 2.8924e+02,
                1.8061e+03, 8.9455e-06, 2.2801e-02, 1.3025e-02, 1.5144e+00],
               dtype=torch.float64)
        ```
    #) Normalize data 
        #. Center by subtracting mean
        #. Normalize by dividing by stdev
        ```
        # 1/sqrt(N) is (non-intuitively) accomadated by torch.var()
        data_normalized = (data - data_mean) / torch.sqrt(data_var)
        ```
        #. QUESTION : How does it know to do it along the correct dimension?
#. 4.3.6 - Finding thresholds
    a) Look at really bad wines...recall target is 'rating'
        ```
        bad_indexes = target <= 3       # no wines are lower than 3..
        bad_indexes.shape, bad_indexes.dtype, bad_indexes.sum()
        # Can slice a la pandas
        bad_data = data[bad_indexes]
        bad_data.shape
        ```
    #) Look at mean of features for bad, mid and good wines
        ```
        mid_data = data[(target > 3) & (target < 7)]    # I don't think pandas can do that
        good_data = data[target >= 7]

        # Get means
        bad_mean = torch.mean(bad_data, dim=0)
        mid_mean = torch.mean(mid_data, dim=0)
        good_mean = torch.mean(good_data, dim=0)

        # Look at df.columns, see obvious pattern in 'chlorides', 'free_sulfur_dioxide'
        # adn 'total_sulfur_dioxide' both decrease as bad -> good
        for i, args in enumerate(zip(df.columns, bad_mean, mid_mean, good_mean)):
                print('{:2} {:20} {:6.2f} {:6.2f} {:6.2f}'.format(i, *args))

         0 fixed_acidity          7.60   6.89   6.73
         1 volatile_acidity       0.33   0.28   0.27
         2 citric_acid            0.34   0.34   0.33
         3 residual_sugar         6.39   6.71   5.26
         4 chlorides              0.05   0.05   0.04
         5 free_sulfur_dioxide   53.33  35.42  34.55
         6 total_sulfur_dioxide 170.60 141.83 125.25
         7 density                0.99   0.99   0.99
         8 pH                     3.19   3.18   3.22
         9 sulphates              0.47   0.49   0.50
        10 alcohol               10.35  10.26  11.42
        ```
    #) Let's threshold on totla_sulfur_threshold
        ```
        total_sulfur_threshold = 141.83
        # slice
        total_sulfur_data = data[:,6]
        predicted_indexes = torch.lt(total_sulfur_data, total_sulfur_threshold)
        # boolean tensor, type, number of wines above threshold
        # --> 2727 total wines
        predicted_indexes.shape, predicted_indexes.dtype, predicted_indexes.sum()

        # Instead of cutting on total_sulfur, cut on target
        # --> 3258 total wines
        actual_indexes = target > 5
        actual_indexes.shape, actual_indexes.dtype, actual_indexes.sum()
        ```
    #) More (3258) actually good wines (i.e. target > 5) than our threshold predicts
       (2727)
    #) Look at intersection
        ```
        # item() gets the value rather than a tensor
        n_matches = torch.sum(actual_indexes & predicted_indexes).item()    # = 2018
        n_predicted = torch.sum(predicted_indexes).item()                   # = 2727
        n_actual = torch.sum(actual_indexes).item()                         # = 3258

        # Fraction of predicted matches are correct
        print(n_matches, n_matches / n_predicted)

        # Fraction of good wines properly identified
        print(n_matches, n_matches / n_actual)
        ```

#. 4.4 - Working with time series
    a) Use Washington DC bike share data.
    #) ![Fig 4.5 - Transforming a 1D, multichannel dataset into a 2D, multichannel dataset by separating the date and hour of each sample into separate axes \label{fig4.5}](figs/fig_4.4.png)
        #. Wants to turn 2D dataset into 3D dataset where the third dimension is
           date, 2nd dimension is time of day [midnight -> midnight], 1st dimension
           is float / catigorical data
#. 4.4.1 - Adding a time dimension
    a) Each row is separate hour of data
    #) See Fig \label{fig4.5}
    #) See : code/p1ch4/4_time_series_bikes.py
    #) NN will need to see sequences of values for each different quantity
    a) Load the data, let's use pandas instead of np.loadtxt()...
        ```
        import pandas as pd
        import torch

        # Convert column dteday to day of the month..
        df = pd.read_csv("data/p1ch4/bike-sharing-dataset/hour-fixed.csv", converters={1: lambda x: float(x[8:10])})

        bikes = torch.from_numpy(df.values)
        ```
    #) Definitions
        #. N = parallel sequences of size C, in this case the time axis with one 
               entry per hour.
        #. C = channel in NN parlance, same as \emph{column} for 1D data

#. 4.4.2 - Shaping the data by the time period
    a) Maybe want to break up 2y dataset into wider observation periods, like days
    #) Definitions
        #. N = number of samples 
        #. C = our 17 channels
        #. L = 24, 1h / day
        #. Total dimension = $N \times C \times L$
    #) See : code/p1ch4/4_time_series_bikes.py
    #) Data dimeension : 
        #. $N \times C \times L$ where
            * $N$ = number of samples
            * $C$ = number of channels (i.e. columns / variables)
            * $L$ = length, in this case 24 (h)
        ```
        print(bikes.shape, bikes.stride())
        # Reshapes Tensor - 
        #   --> last two args, say the shape we want the other two to be
        #   --> The '-1' means to calculate the last thing based off args[1,2]
        daily_bikes = bikes.view(-1, 24, bikes.shape[1])
        print(daily_bikes.shape, daily_bikes.stride())
        # torch.Size([730, 17, 24]), (408, 1, 17)

        daily_bikes = daily_bikes.transpose(1, 2)
        print(daily_bikes.shape,daily_bikes.stride())
        # (torch.Size([730, 17, 24]), (24, 17520, 1))
        ```
        #. QUESTION : I think his bikes.stride() is WRONG?  Since it is related to
                      storage in memory, there is a chance that it is platform 
                      dependent
        #. ANSWER (maybe?) : How data is stored could be OS dependent.
        #. Stride is telling us that advancing by 1 along the hour dimension
           (the second dimension) requires us to advance by 17 places in the
           storage 
    #) The data
        #. Could chunk into 1 week (168h) period, but using daily chunks will likely
           take advantage of the daily rhythm
        #. All dependant on data set being divisible by 24 and not having gaps in data
        #. Missing data is filled in, mostly early morning hours and assumes the
           data is 0, which is why it wasn't recorded
       
    a) Get Bike Time sharing series
        #. https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
    #) ![Fig 4.5 - Transforming a 1D, multichannel dataset into a 2D, multichannel dataset by separating the date and hour of each sample into separate axes\label{fig4.4}](figs/fig_4.4.png)
        #. Goal is to convert flat 2D and transform it to 3D
        #. 3rd dimension is time..
#. 4.4.3 - Ready for training
    a) Let's do the one-hot encoding method
        ```
        first_day = bikes[:24,:].long()
        weather_onehot = torch.zeros(first_day.shape[0], 4)

        # 9th column is orginal weather data
        first_day[:,9]
    
        # Now use one-hot encoding, recall this is really ordinal data.., one hot
        # encoding is best used for categorical data

        # -1 b/c onehot coding is 0 indexed..
        # --> modifies in place
        weather_onehot.scatter_(dim=1,
                                index=first_day[:,9].unsqueeze(1).long() -1,
                                value=1.0)

        # Append / cat onehot as columns to bikes
        torch.cat((bikes[:24], weather_onehot), 1).shape

        # Can do same w/ reshaped daily_bikes, recall shape = [730, 17, 24]
        # --> Note here that we are making it the same dimension as the number
        #     of days which is different from above where we only handled one day
        daily_weather_onehot = torch.zeros(daily_bikes.shape[0], 4, 
                                           daily_bikes.shape[2])
        daily_weather_onehot.shape
        # torch.Size([730, 4, 24])

        # Now expand one-hot encoding
        daily_weather_onehot.scatter_(1, daily_bikes[:,9,:].long().unsqueeze(1) - 1, 1.0)

        # Now concatenate along C dimension, where shape = (B, C, L)
        daily_bikes = torch.cat((daily_bikes, daily_weather_onehot), dim=1) 
        daily_bikes.shape
        # torch.Size([730, 21, 24])

        # Instead of just treating like a categorical variable. 
        # --> Normalize column 9
        daily_bikes[:, 9, :] = (daily_bikes[:, 9, :] - 1.0) / 3.0
        daily_bikes[:,9,:].unique()
        # tensor([0.0000, 0.3333, 0.6667, 1.0000], dtype=torch.float64)

        # df.columns[10] == temp(erature)
        temp = daily_bikes[:, 10, :]
        temp_min = torch.min(temp)
        temp_max = torch.max(temp)
        daily_bikes[:, 10, :] = ((daily_bikes[:, 10, :] - temp_min) /
                                 (temp_max - temp_min))
        ## Alternatively, get unitary stdev
        daily_bikes[:, 10, :] = ((daily_bikes[:, 10, :] - torch.mean(temp)) /
                                  torch.std(temp))
        ```
    #) Many ways to handle data
        #. With all floating point values, want to scale to either [-1,1] or [0,1]
        #. Or can subtract mean and divide by std. dev.
            * mean = 0, and stdev = 1
        #. IMPORTANT

    #) Definition
        #. 'standardize' : like 'normalize' but making it unit standard deviation.

#. 4.5 - Representing text
    a) Recurrent Neural Networks (RNN)
        #. Successful with text categorization, text generation and automated   
           translation systems
    #) Transformers, more flexible to incorporate past information has made a big 
       splash
        #. Previously, NLP workloads had sophisticated multistage pipelines that 
           included rules encoding grammar.
        #. Now you just use the corpora directly, let rules emerge
#. 4.5.1 - Converting text to numbers
    a) Use gutenberg project (www.gutenberg.org) or Wikipedia articles
    #) Load Jane Austen's Pride and Prejudice from Gutenber website
        ```
        with open('data/p1ch4/jane-austen/1342-0.txt', encoding='utf8') as f:
            text = f.read()
        ```
#. 4.5.2 - One-hot-encoding characters
    a) ASCII = 8 bits for English language
        #. Unicode = UTF-8, UTF-16, UTF-32
    #) Limit One-hot encoding to ASCII
    #) Split text into lines, pick one to look at
        ```
        lines = text.split('\n')
        line=lines[200]

        # One hot encoding 
        letter_t = torch.zeros(len(line), 128)
        letter_t.shape
        # torch.Size([70, 128])

        for i, letter in enumerate(line.lower().strip()):
            # ord maps letter to ASCII position (?)
            letter_index = ord(letter) if ord(letter) < 128 else 0
            letter_t[i][letter_index] = 1
        ```

#. 4.5.3 - One-hot-encoding characters
    #) Now let's one-hot encode the words rather then letters
        ```
        # Strip punctuation, lowercase
        def clean_words(input_str):
            punctuation = '.,;:"!?”“_-'
            word_list = input_str.lower().replace('\n',' ').split()
            word_list = [word.strip(punctuation) for word in word_list]
            return word_list

        words_in_line = clean_words(line)
        words_in_line
        # ['impossible', 'mr', 'bennet', 'impossible', 'when', 'i', 'am', 'not', 'acquainted', 'with', 'him']

        # Now find all unique words on corpus
        word_list = sorted(set(clean_words(text)))

        # Map a word to an index in word_list
        word2index_dict = {word: i for (i, word) in enumerate(word_list)}

        len(word2index_dict), word2index_dict['impossible']
        # (7261, 3394)

        word_t = torch.zeros(len(words_in_line), len(word2index_dict))
        # torch.Size([11, 7261]), 11 words, 7261 options

        for i, word in enumerate(words_in_line):
            word_index = word2index_dict[word]
            word_t[i][word_index] = 1
            print('{:2} {:4} {}'.format(i, word_index, word))
            #  0 3394 impossible
            #  1 4305 mr
            #  2  813 bennet
            #  3 3394 impossible
            #  4 7078 when
            #  5 3315 i
            #  6  415 am
            #  7 4436 not
            #  8  239 acquainted
            #  9 7148 with
            # 10 3215 him
        ```
    #) Trade off between character vs. word level encoding. 
        #. Many fewer chars than words, not much meaning but short and concise
        #. Words have actual meaning, but gets large and bloated
    #) Compromise is to use `byte pair encoding`, use pairs of letters until reaches
       prescribed dictionary size
    #) ![Fig 4.6 - Three ways to encode a word \label{fig4.6}](figs/fig_4.6.png)

#. 4.5.4 - Text embeddings
    a) One-hot encoding 
        #. Works well, but once the number of possibilities is unbounded (e.g.
           with one book, there are over 7000 items)
        #. Could dedupe words, condense alternate spellings, collapse past and
           future tense. Still would be HUGE
            * Everytime we encounter a new word, would have to add a new column to
              the vector which would mean adding new weights to the model to
              account for that new vocabulary entry 
        #. How can we compress our encoding down to a more manageable size and put
           a cap on the size growth?
            * Instead of a sparse matrix with MANY 0's and only 1 per column, 
              use floating point values.  Use 100 floats to represent all words.
            * Trick is to find an effective way to map individual words into the
              space 
            * THIS is called an EMBEDDING
        #. Could randomly map to words to numbers in float
            * This would neglect distance between words based on meaning or context
        #. Instead, could have a 2D embedding.  One axis is nouns, the other is
           adjectives
            * In reality there are 100-1000 dimensions
        #. ![Fig 4.7 - Manual Word Embeddings \label{fig4.7}](figs/fig_4.7.png)
        #. Can use NN to automate this work, see word2vec for an example
#. 4.5.5 - Text embeddings as a blueprint
    a) Embeddings are useful whenever one-hot encodings become burdensome
#. 4.6 - Conclusion


Chapter 5 : The mechanics of learning
=============================================
1. 5.1 - A timeless lesson in modeling
    a) Took Kepler 6 years to figure out his laws of motion
        #. Took data from Tycho Brahe's data
        #. ![Fig 5.1 - Kepler considers multiple candidate models\label{fig5.1}](figs/fig_5.1.png)
    #) Kepler's laws
        #. First law : The orbit of every planet is an ellipse with the Sun at one
                       of the two foci.
        #. Second law : A line joining a planet and the Sun sweeps out equal areas
                        during equal intervals of time”
    #) How did Kepler get the shapes of eccentricity?
        #. Essentially, Kepler had to try different shapes, using a certain number
           of observations to find the curve, then use the curve to find some more
           positions, for times when he had observations available, and then check
           whether these calculated positions agreed with the observed one
    #) Over six years, Kepler
        #. Got good data from Tycho Brahe
        #. Tried to visualize the data b/c he thought something fishy was going on 
        #. Chose simplest possible model that had a chance to fit the data (an
           ellipse)
        #. Split the data so he could work on part of it and keep an independent set
           for validation
        #. Started w/ tentative eccentricity and size for ellipse and iterated
           until model fit the observations
        #. validated model on independent observations
        #. looked back in disbelief
    #) This is basically the same process used by modern data scientists
#. 5.2 - Learning is just parameter estimation
    a) Don't worry about planetary motion, focus on 2nd hardest problem in physics :
       calibrating instruments
        #. ![Fig 5.2 - Our mental model of the learning process\label{fig5.2}](figs/fig_5.2.png)
    #) Training process
        #. Forward pass : fed input data
        #. Calculate error by comparing predicted values with ground truth
        #. Use chain rule to calculate derivative and use it to update the weights 
           in the direction of decreasing the error.
        #. Complicated paragraph, you'll understand soon
    #) Let's work with a noisy dataset, build a model and implement a learning 
       algorithm for it. 
        #. We'll do everything by hand and by end of chapter we'll have PyTOrch do
           the heavy lifting.
#. 5.2.1 - A hot problem
    a) Convoluted problem.  We have a wall thermometer, that doesn't have units
#. 5.2.2 - Gathering some data
    a) See : code/p1ch5/1_parameter_estimation.py
#. 5.2.3 - Visualizing the data
    a) ![Fig 5.3 - Our unknown data just might follow a linear model\label{fig5.3}](figs/fig_5.3.png)
        #. $t_c$ is on y-axis
        #. $t_u$ is on x-axis
        #. Looks linear
#. 5.2.4 - Choosing a linear model as a first try
    a) $t_c$ and $t_u$ might be linearly related.
    #) Perhaps relation is :
        $$
        t_c = w \times t_u + b
        $$
        #. $w$ is the 'weight'
        #. $b$ is the 'bias'
    #) Let's fit a line..
#. 5.3 - Less loss is what we want
    a) DEFINITION : Loss function :
        #. A function that computes single numerical value that learning process
           will attempt to minimize
    #) Loss function
        #. Difference between truth and predicted output values
        #. In this case it would be $t_p - t_c$
        #. Want it to be a positive value, so options are
            #. $\abs(t_p - t_c)$ or $(t_p - t_c)^{2}$
            #. Both have a min at 0 and grow monotonically (i.e. it never decreases)
            #. Both are called \emph{convex}
        #. ![Fig 5.4 - Absolute difference verses difference squared\label{fig5.4}](figs/fig_5.4.png)
        #. Since model is linear, loss as a function of $w$ and $b$
        #. Prefer $(t_p - t_c)^{2}$ b/c it is nicer behaved around min.
#. 5.3.1 - From problem back to PyTorch
    a) See code/p1ch5/1_parameter_estimation.py for this section
#. 5.4 - Down along the gradient
    a) Use gradient descent for optimization
    #) ![Fig 5.5 - A cartoon depiction of the optimization process, where a person with knobs for $w$ and $b$ searches for the direction to turn the knobs that make the loss decrease \label{fig5.5}](figs/fig_5.5.png)
#. 5.4.1 - Decreasing loss
    a) Goal is to compute the rate of change of the loss w/r/t each parameter and
       modify each parameter in direction of decreasing loss.
        #. eqn 
            $$
                loss_rate_of_change_w = \
                    \frac{(loss_{fn}(model(t_{u}, w + delta, b), t_{c}) - 
                          loss_{fn}(model(t_{u}, w - delta, b), t_{c}))}{2 * delta} 
            $$
        #. This is simple the $(final - initial) / dx$
    #) See : `code/p1ch5/1_parameter_estimation.py` for further notes
        #. Key takeaways : 
            * loss function compares 'model' to 'truth' values
#. 5.4.2 - Getting analytical
    a) It is challenging to know what delta should be
    #) ![Fig 5.6 - Differences in the estimated directions for descent when evaluating them at discrete locations vs. analytically \label{fig5.6}](figs/fig_5.6.png)
    #) Computing the derivatives
        #. Compute derivative of loss function...use chain rule
            * Recall $t_c$ is the truth value, $t_p$ is the value predicted by model
            * as a function of $dw$
                $$
                    \frac{d loss_fn}{dw} 
                        \& = \frac{d \frac{\sum_{i}^{N} (t_p - t_c)^{2}}{N}}{dw}    \\
                        \& = 2 \frac{(t_p - t_c)}{N} \times (\frac{d t_p}{dw} - \cancelto{0}{\frac{d t_c}{dw}})   \\
                        \& = 2 \frac{(t_p - t_c)}{N} \times (\frac{d t_p}{dw})        \\
                        # b/c t_p is predicted by model, lets sub           \\
                        # model(t_u, w, b) = w * t_u + b = t_p              \\
                        \& = 2 \frac{(t_p - t_c)}{N} \times (\frac{d (w \times t_u + b}}{dw}))    \\
                        \& = 2 \frac{(t_p - t_c)}{N} \times (t_u)                     \\
                $$
            * as a function of $db$
                $$
                    \frac{d loss_fn}{db} 
                        \& = \frac{d loss_fn}{d t_{p}} \frac{d t_{p}}{db}   \\
                        \& = \frac{d \frac{\sum_{i}^{N} (t_p - t_c)^{2}}{N}}{d t_{p}} \frac{d t_{p}}{db}   \\
                        \& = 2 \frac{\sum_{i}^{N} (t_p - t_c)}{N}\cancelto{1}{\frac{d t_{p}}{d t_{p}}} \frac{d t_{p}}{db}   \\
                        \& = 2 \frac{\sum_{i}^{N} (t_p - t_c)}{N} \frac{d (w \times [t_{u1}, t_{u2}, ..., t_{uN}] + b}{db}   \\
                        \& = 2 \frac{\sum_{i}^{N} (t_p - t_c)}{N} \cancelto{1}{\frac{db}{db}}   \\
                        \& = 2 \frac{\sum_{i}^{N} (t_p - t_c)}{N} \\
                $$
    #) ![Fig 5.7 - The derivative of the loss function with respect to the weights\label{fig5.7}](figs/fig_5.7.png)
    #) QUESTION : On p115, how doe they end up with $t_p.size(0)$
        #. ANSWER : loss function actually returns squared_diffs.mean()
        #. ANSWER : Turns out that part of the issue is that they don't do the 
                    full chain rule in this equation
    #) Defining the Gradient Function
        #. 
#. 5.4.3 - Iterating to fit the model
    a) One step in a training loop where params for all training samples is an
       `epoch`
    #) QUESTION : Why in code/p1ch5/1_parameter_estimation.py is grad_fn do a 
                  'sum' at the end?  
        #. ANSWER : 
    #) See : code/p1ch5/1_parameter_estimation.py for details
        #. LOOP 1 : does NOT converge
            * Overtraining
            * ![Fig 5.8 - Diverging optimization on a convex function (parabola-like) due to large steps. Bottom : Converging optimization with small steps\label{fig5.8}](figs/fig_5.8.png)
            * Can do \emph{hyperparameter tuning}...e.g. making a smaller learning
              rate
            * Usually change learning rate by orders of magnitude
        #. LOOP 2 : 
            * w/ learning_rate = 1e-4
            * It is stable, but stalls out.
            * Could do \emph{adaptive} learning rate...
#. 5.4.4 - Normalizing Inputs
    a) At somepoint in LOOP 2, the ratio of the gradient $\frac{w}{b} \sim 60$
        #. Issue is that changes in $w$ COMPLETELY outweigh changes in the bias.
        #. Scaling at different scales is a big Gotchya
        #. Really need a different learning rate
    #) See Loop2, w/ learning_rate = 1e-4
        #. levels hout at w.sum(), b.sum() = (-0.0533, 3.0231)
        #. QUESTION : I think there is a typo somewhere b/c for me it is $b$ that
                      is 50x larger. Thoughts?
        #. ANSWER : Maybe (?) I was printing the \emph{gradient} NOT the parameters
            * Final values of (w,b) = (0.2327, -0.0438)
    #) For Loop 3 :
        #. Not normalizing, but just scaling down
        #. Note that learning rate is 100x larger than Loop 2, with similar results
        #. Multiple ways to 'beat params' into submission.  Normalizing (or close
           to it) is the easiest thing to do.
    #) For Loop 4 : 
        #. Converges to :     Params: tensor([  5.3671, -17.3012])
        #. Concludes it was showing Fahrenheit all along..
            * QUESTION : How?
                ```
                (Pdb) 5.3671 / -17.3012
                -0.310215476383141
                (Pdb) (5.3671 / -17.3012)**-1
                -3.223565799034861
                ```
            * ANSWER :
                #. Equation for converting Fareinheit to Celcius is 
                    $$
                        T_{C} &= (T_{F} - 32) \times \frac{5}{9} \\
                              &= (T_{F} - 32) \times \frac{5}{9} \\
                              &= \frac{5}{9} T_{F} - 17.7 \\
                    $$
                #. Note that our final params are $[w,b] = [5.3671, -17.3012]$. 
                #. We need to divide our $w$ by 10 and we get close to $\frac{5}{9}$
#. 5.4.5 - Visualizing (again)
    a) The plot :
        * ![Fig 5.9 - The plot of our linear-fit model vs input data \label{fig5.9}](figs/fig_5.9.png)
#. 5.5 - PyTorch's autograd: Backpropagating all things
    a) Basic requirement is that all functions we work with are differentiable
    #) In this example, the derivative was computed analytically
        #. Not feasable for complex models
    #) PyTorch autograd to the rescue!
#. 5.5.1 - Computing the gradient automatically
    a) PyTorch autograd to the rescue!
        #. PyTorch tensors remember where they come from in terms of operations and
           parent tensors that originated them
        #. Can automatically provid chain of derivatives of such operations w/r/t
           inputs
        #. Ergo, we don't need to derive derivatives by hand...hooray
    #) Applying autograd, see : code/p1ch5/2_autograd.ipynb
    #) Using the Grad Attribute
        #. Notice `requires_grad=True`, tells any daughter tensor of operations
           with `params` (a tensor) will have access to the derivative populated as
           grad attribute of the `params` tensor
            * NOTE : that this is put on the parent tensor...
        #. In general, all PyTorch tensors have an attribute named `grad`
            * Normally its `None`
        #. To populate gradient, just need to start w/ a tensor with
           `requires_grad=True`
            * Call model, compute the loss, then call backward on the `loss` tensor
        #. NOTE : passing `*params` to model() is SHORT HAND for unpacking 
                  variables
        #. ![Fig 5.10 - The forward graph and backward graph of the model as computed with autograd \label{fig5.10}](figs/fig_5.10.png)
            * When `loss.backward()` is called, PyTorch traverses the graph in the 
              reverse direction to compute the gradients
            * QUESTION : 
                + What does the notation $\bar{y}$ mean?  Usually in other books
                  the 'bar' denoted a predicted value.
    #) QUESTION : 
        #. Q : In code/p1ch5/2_autograd.py, why square the loss_fun()? Don't we want
              the direction?
            * A : We get the direction when we take the derivative, duh.
        #. What happens if there is a daughter tensor who has two parents, one
           with `requires_grad=True` and the other is `requires_grad=False`
    #) QUESTION (20260527) : 
        #. I don't understand 5.10 given the derivatives that I calculated in 
           code/p1ch5/2_autograd.py
            + Also, what does the yellow arrow mean?  The inverse operation?
        #. Where is the 'mean' in Fig 5.10
        #. Why in 5.10 a is $x$ requires_grad=False?
        #. Where is the 'mean' in fig 5.10?
    #) GOTCHYA :
        #. tensor.backward() 'accumulates' the derivatives. Therefore at each 
           step in the loop, you very likely need to 'zero' it out.
    #) p125
        #. I've wasted so much time on this page trying t 
    #) QUESTION : What are the details here of how the backward() calculation works?
        #. Asked Claude : 
            I'm trying to understand how pytorch tracks the computing the
            derivative of functions using the backward.  Please explain this and
            include the low level details of what is going on behind the scenes
        #. Answer from Claude (Sonnet 4.6) :
            * The Core Idea: Dynamic Computational Graphs
                + PyTorch builds a dynamic computational graph (DAG) as you run
                  forward operations. Every Tensor with requires_grad=True
                  participates in this graph. When you call .backward(), PyTorch
                  traverses the graph in reverse, applying the chain rule.
            * What a tensor actually holds
                + data : the raw numerical values
                + grad : accumulated gradient (populated after .backward())
                + grad_fn : a reference to the Function node that created this
                            tensor (or None if it's a leaf)
            * Example
                ```
                (Pdb) x = torch.tensor([2.0], requires_grad=True)
                (Pdb) y = x ** 2
                (Pdb) z = y * 3
                (Pdb) print(z.grad_fn)
                <MulBackward0 object at 0x12f0e1b40>
                (Pdb) print(z.grad_fn.next_functions)
                ((<PowBackward0 object at 0x12f0e1d20>, 0), (None, 0))
                (Pdb) print(z.grad_fn.next_functions[0][0].next_functions[0][0])
                <AccumulateGrad object at 0x12f0e1a50>
                ```
            * Chain of `grad_fn` pointers is the computational graph
            * There was lots of inconsistent non-sense as I went down this route
              I gave up b/c I'm not spending my evening debugging an AI model's 
              hallucinations
        #. Answer from Claude (Fable 5) :
            * PyTorch uses reverse-mode automatic differentiation with a
              dynamically built computation graph. Here's how it works from top to
              bottom.
            * The core idea: build a graph during the forward pass
              Every time you perform an operation on a tensor with
              requires_grad=True, PyTorch doesn't just compute the result — it also
              records how to compute the gradient of that operation, linking these
              records into a directed acyclic graph (DAG). Calling .backward()
              walks that graph in reverse.
                ```
                x = torch.tensor(2.0, requires_grad=True)
                y = x ** 2
                z = y * 3
                print(z.grad_fn)                     # <MulBackward0>
                print(z.grad_fn.next_functions)      # ((<PowBackward0>, 0),)
                ```
            * Each result tensor carries a grad_fn — a node representing the
              backward function of the op that produced it. The graph is made of
              these backward nodes, not the tensors themselves; tensors are just
              edges between nodes.

            * What happens on every forward op. Low level, when you call something
              like y = x * w:
                1. Dispatch: The call goes through PyTorch's dispatcher. If any
                   input has requires_grad=True and grad mode is on, the
                   Autograd dispatch key intercepts before the actual kernel
                   runs.
                2. Node creation: An autograd Node (C++, e.g. MulBackward0,
                   defined in code generated from derivatives.yaml at build
                   time) is heap-allocated. derivatives.yaml is where PyTorch
                   declares the symbolic derivative formula for each of its
                   ~2000 ops.
                3. Saving inputs: The node saves whatever the derivative
                   formula needs. For mul, the gradient w.r.t. x is
                   grad_out * w, so it saves w (and x for the other input).
                   These are stored as SavedVariables — which record the tensor
                   plus its version counter value.
                4. Edge wiring: The node's next_edges are set to point at the
                   grad_fns of the inputs (or to an AccumulateGrad node if the
                   input is a leaf tensor). This is what links the graph.
                5. Kernel executes: The real math runs (redispatched below
                   the autograd layer).
                6. Output annotation: The output tensor's grad_fn is set to
                   the new node, with an output_nr identifying which output
                   of the node it is.
            * Leaf tensors (created by you, not by an op) have no grad_fn; instead
              they get an AccumulateGrad node as their graph endpoint, whose job
              is to add incoming gradients into .grad.
            * What .backward() actually does
                - z.backward() is really torch.autograd.backward(z,
                  grad_tensors=torch.ones_like(z)) — you're seeding the output
                  gradient (this is why non-scalar outputs require an explicit
                  gradient argument: autograd computes vector–Jacobian products,
                  vᵀJ, never full Jacobians).
            * The C++ engine (torch/csrc/autograd/engine.cpp) then:
                1. Builds a GraphTask: it does a quick traversal from the root
                   grad_fn to count, for each node, how many dependencies (incoming
                   gradients) it must wait for. This is effectively a
                   topological-sort setup.
                2. Executes with ready queues: nodes whose dependency count hits
                   zero go into a ready queue and get executed by worker threads
                   (one per device — CPU graph work and each GPU's nodes are
                   handled on their own thread; this is why backward can overlap
                   across GPUs).
                3. Runs each node: calling a node applies its apply() — e.g.
                   MulBackward0::apply(grad_output) returns grad_output * saved_w
                   and grad_output * saved_x, one gradient per input edge.
                4. Routes gradients along edges: each output gradient is sent to
                   the corresponding next_edge. If multiple paths flow into the
                   same node (a tensor used twice), the engine sums the incoming
                   gradients into an input buffer before the node runs — this is
                   the multivariate chain rule happening mechanically.
                5. Terminates at AccumulateGrad: which does leaf.grad += incoming
                   (accumulation, which is why you call optimizer.zero_grad()).
                6. Frees the graph: by default, saved tensors are released as
                   nodes finish (retain_graph=False), so calling backward twice
                   fails unless you opt out.
            * Worked example
                ```
                # For z = 3x² with x = 2:
                seed: dz/dz = 1
                MulBackward0: saved 3       → passes 1 * 3 = 3 to PowBackward0
                PowBackward0: saved x, exp=2 → passes 3 * 2x = 3 * 4 = 12 to AccumulateGrad
                AccumulateGrad: x.grad += 12
                ```
            * Each node only ever computes a local derivative times the incoming
              gradient — no node knows the full function.
            * Important low-level details :
                + Version counters and in-place ops. Every tensor has a version
                  counter bumped on in-place mutation. When a SavedVariable is
                  unpacked during backward, it checks that the version matches
                  what was saved — if you mutated a tensor that backward needs,
                  you get the famous "one of the variables needed for gradient
                  computation has been modified by an inplace operation" error
                  rather than silently wrong gradients.
                + Memory cost. The saved tensors are the memory cost of training
                  — activations are kept alive by the graph until backward
                  consumes them. torch.utils.checkpoint trades compute for memory
                  by not saving them and re-running the forward inside backward.
                + Custom ops. torch.autograd.Function lets you define both halves
                  yourself; ctx.save_for_backward(...) is the Python surface of
                  the same SavedVariable machinery:
                    ```
                    class Square(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx, x):
                            ctx.save_for_backward(x)
                            return x ** 2
                        @staticmethod
                        def backward(ctx, grad_out):
                            (x,) = ctx.saved_tensors
                            return grad_out * 2 * x
                    ```
                + Dynamic ("define-by-run") graphs. The graph is rebuilt from
                  scratch every forward pass, which is why Python control flow
                  (loops, ifs, recursion) just works — autograd only ever sees
                  the ops that actually executed.
                + Higher-order gradients. backward(create_graph=True) makes the
                  backward pass itself record a graph, so you can differentiate
                  gradients (e.g. for Hessian-vector products).
                + no_grad / inference mode. torch.no_grad() flips a thread-local
                  flag so the autograd dispatch key is skipped — no nodes
                  allocated, no tensors saved.
                + If you want to poke at the machinery yourself, inspecting
                  tensor.grad_fn.next_functions recursively, registering
                  tensor.register_hook(fn) to watch gradients flow, and reading
                  tools/autograd/derivatives.yaml in the PyTorch repo are the
                  three best entry points.
        #. At this point (2026-08-21), I'm just going to accept that this is
           hard to understand and that it is working as expected.  Hopefully, 
           some day I will understand this, but at this point I just need to move
           on
    #) Onto p126
        #. Reviewing code/p1ch5/2_autograd.py
            * See code for additional notes / details
        #. QUESTION : From the text "When using autograd, we usually avoid
                      inplace updates because PyTorch’s autograd engine might
                      need the values we would be modifying for the backward pass."
                      Why would this matter b/c we already called the backward pass?
            * Shrug
#. 5.5.2 - Optimizers a la carte
    a) See : class `torch.optim` 
    #) ![Fig 5.11 - Conceptual Diagram of Optimizers\label{fig5.11}](figs/fig_5.11.png)
        #. Each optimizer exposes two methods
            * `zero_grad()` and `step()`
    
    #) See : code/p1ch5/3_optimizers.py for example of using a gradient descent
             optimizer
        #. To train a neural network (NN) on same data and same loss function, all we
           need to do is change the `model()`.  
            * Doesn't make much sense, since converting from Celsius to Fahrenheit
              is simply a linear transformation
            * NN allows us to remove arbitrary assumptions about shape of function
              we are approximating
                + Can even train on highly non-linear functions

#. 5.5.3 - Training, validation, and overfitting
    a) Recall, Kepler kept part of his data aside to validate his models on 
       independent observations
        #. Really obtuse discussion akin to fitting N points w/ N'th order
           polynomial and trying to extrapolate with it.
        #. Highly adaptable models will tend to use many paramters to fit data by
           minimizing loss at all data points.
        #. E.g. 'Over-fitting'

    #) ![Fig 5.12 - Conceptual representation of dataproducing process and the collection and use of training data and independent validation data \label{fig5.12}](figs/fig_5.12.png)
    #) (IMPORTANT) Steps to combat overfitting (repeated below)
        #. Recognize that it might happen
        #. rule 1: if the training loss is not decreasing, chances are the model is
                   too simple for the data.  Alternately, the data just might not
                   contain meaningful information
        #. rule 2: if the training loss and the validation loss diverge, we’re
                   overfitting.

    #) Evaluating the training loss
        #. E.g. if our unknown thermometer was measuring on a logaritmic scale
        #. Deep NN can approximate complicated functions, given that there are
           enough parameters (i.e. neurons) is enough
            * IMPORTANT concept
        #. rule 1: if the training loss is not decreasing, chances are the model is
                   too simple for the data.
            * The other possibility is that our data just doesn’t contain
              meaningful information that lets it explain the output: if the nice
              folks at the shop sell us a barometer instead of a thermometer, we
              will have little chance of predicting temperature in Celsius from
              just pressure,
    #) Generalizing to the Validation Set
        #. If validation data loss function doesn't along with the decrease with
           training loss, overfitting is occurring. 
        #. rule 2: if the training loss and the validation loss diverge, we’re
                   overfitting.
        #. E.g. ![Fig 5.13 - Rather extreme example of overfitting \label{fig5.13}](figs/fig_5.13.png)
            * Looks like fitting N data w/ Nth order polynomial
            * Could be from piece-wise polynomial or really large NN
        #. How do we prevent overfitting?
            * Want sensible behavior between points
            * Be sure to collect enough data for the process
                + Imagine that above data was actually generated by a coarsley 
                  sampled sinosoidal process?
            * Can add a `penalization term` to the loss function
                + Makes it cheaper for model to behave smoothly and change more
                  slowly
            * Could add noise to input samples to artifically create new data
              points in between the training data samples
            * First thing to do, make model simpler
                + makes it more smooth
            * Strategy : increase model size until it fits, then scale it down
                         until it stops overfitting
                + IMPORTANT
    #) Splitting a Dataset
        #. See : code/p1ch5/3_optimizers.py 
        #. Validation set is really small (e.g. '2')
            * Note validation loss is larger than training loss, but generally
              converges
            * Not larger than an order of mag
            * Generally want training and validation loss to be close to the same.
        #. ![Fig 5.14 - Overfitting scenarios \label{fig5.14}](figs/fig_5.14.png)
            * A : NOT LEARNING :
                + training & validation loss don't change, models isn't learning
                + Either no information in data or insufficient capacity of model
            * B : OVERFITTING :
                + Training loss decrease while validation loss increases 
            * C : NO OVERFITTING 
                + Model could be improved b/c training / loss decreasing identically
            * D : OVERFITTING UNDER CONTROL
                + training / validation losses have different values but similar 
                  trends


#. 5.5.4 - Autograd nits and switching it off
    a) See : code/p1ch5/3_optimizers.py 
        #. We only ever call `backward()` on `train_loss`
        #. But `model()` was evaluated twice, once on `train_t_u`, `val_t_u`
            * Question : Won't this confurse `backward()`?
            * Answer   : 
                + The first line in the training loop evaluates model on train_t_u
                  to produce train_t_p. Then train_loss is evaluated from train_t_p.
                + Creates a computation graph that links train_t_u to train_t_p to
                  train_loss.
                + When model is evaluated again on val_t_u, it produces val_t_p and
                  val_loss. In this case, a separate computation graph will be
                  created that links val_t_u to val_t_p to val_loss. Separate
                  tensors have been run through the same functions, model and
                  loss_fn, generating separate computation graphs, as shown in
                  figure 5.15.
                + ![Fig 5.15 - Overfitting scenarios \label{fig5.15}](figs/fig_5.15.png)
        #. Calling `val_loss.backward()`, would clobber the derivatives w/r/t
           `params` b/c accumulate on top
#. 5.7 Exercise
#. 5.8 Summary
    a) Linear models are the simplest reasonable model to use to fit data.
    #) Convex optimization techniques can be used for linear models, but they do
       not generalize to neural networks, so we focus on stochastic gradient
       descent for parameter estimation.
    #) Deep learning can be used for generic models that are not engineered for
       solving a specific task, but instead can be automatically adapted to
       specialize themselves on the problem at hand.
    #) Learning algorithms amount to optimizing parameters of models based on
       observations. A loss function is a measure of the error in carrying out
       a task, such as the error between predicted outputs and measured values.
       The goal is to get the loss function as low as possible.
    #) The rate of change of the loss function with respect to the model
       parameters can be used to update the same parameters in the direction of
       decreasing loss.
    #) The optim module in PyTorch provides a collection of ready-to-use
       optimizers for updating parameters and minimizing loss functions.
    #) Optimizers use the autograd feature of PyTorch to compute the gradient
       for each parameter, depending on how that parameter contributes to the
       final output. This allows users to rely on the dynamic computation graph
       during complex forward passes.
    #) Context managers like with torch.no_grad(): can be used to control
       autograd’s behavior.
    #) Data is often split into separate sets of training samples and validation
       samples. This lets us evaluate a model on data it was not trained on.
    #) Overfitting a model happens when the model’s performance continues to
       improve on the training set but degrades on the validation set. This is
       usually due to the model not generalizing, and instead memorizing the
       desired outputs for the training set.



Chapter 6 : Using a nerual network to fit the data 
=============================================
1. Intro
    a) ![Fig 6.1 - Mental Model of Learning process, as implemented in Ch. 5\label{fig6.1}](figs/fig_6.1.png)
    #) Will apply NN to temperature problem.


#. 6.1 - Artificial neurons 
    a) Jargon change : \emph{artificial neural network} -> \emph{neural network}
    #) 'Neuron'     
        #. Building block, see Fig 6.2 :
            * ![Fig 6.2 - An artificial neuron: a linear transformation enclosed in a nonlinear function\label{fig6.2}](figs/fig_6.2.png)
        #. At core, just linear transformation. Steps 
            * Multiplying input by a number, i.e. \emph{weight}
            * Adding a constant, i.e. \emph{bias}
            * Apply fixed nonlinear function, i.e. \emph{activation function}
        #. Written as 
            * Eqn :
                $$
                    o = f(w \times x + b)
                $$
            * Variabls :
                +  $x$ = input
                +  $w$ = weight
                +  $b$ = bias
                +  $f$ = activation function
                +  $o$ = output
            * All these values can be either 'scalars' or 'vectors'
    #) ![Fig 6.2 - An artificial neuron: a linear transformation enclosed in a nonlinear function\label{fig6.2}](figs/fig_6.2.png)
        #. https://pubmed.ncbi.nlm.nih.gov/13602029/


#. 6.1.1 - Composing a multilayer network 
    a) Multilayer neural network
        #. ![Fig 6.3 - neural network with three layers \label{fig6.3}](figs/fig_6.3.png)
        #. Eqns
            ```
            x_1 = f(w_0 * x + b_0)          # Layer 1
            x_2 = f(w_1 * x_1 + b_1)        # Layer 2
            ...
            y = f(w_n * x_n + b_n)          # Layer N.. final output
            ```
        #. w_0 can be a vector, so it holds an ENTIRE layer.


#. 6.1.2 - Understanding the error function 
    a) Important diff between NN and our prev linear model is the 'error function'
        #. linear model
            * loss (error?) function was convex w/ clearly defined min.
        #. NN model 
            * Do NOT have same property of convex error surface
            * Not even when using error-squared loss function!
            * Trying to get all of the parameters, when acting in concert, to
              produce a useful output
            * A reason neural networks have non-convex error surfaces is due to the
              activation function
        

#. 6.1.3 - All we need is activation 
    a) Activation plays two roles
        #. Inner parts of model, has different slopes at different values.
            * Permits it to approximate arbitrary functions
        #. At last layer of Network, has role of concentrating the outputs of
           preceding linear operation into a given range.
            * e.g. if you want the ranking to be on the scale of 0-10, the
                   output of matrix multiplications can take value from 0 - float32

    #) Capping the output range
        #. Could just threshold...all values below a value get set to 0.
            * See torch.nn.Hardtanh

    #) Compressing the output range
        #. Examples
            * Use sigmoid... $\frac{1}{1+ e^{-x}}$
            * torch.tanh
            * Properties 
                + have range of [0,1] or [-1,1]
                + Have constant slope at $x == 0$.
                + Sensitive in 'middle' at $x==0$
        #. ![Fig 6.4 - Dogs, bears and garbage trucks being mapped to how dog-like they are via `tanh` activation function \label{fig6.4}](figs/fig_6.4.png)
            * Garbage trucks are very much NOT dogs
            * Bears are in the middle 
            * Good doggo is very much in the RANGE


#. 6.1.4 - More activation functions
    a) ![Fig 6.5 - A collection of common and not-so-common activation functions \label{fig6.5}](figs/fig_6.5.png)
        #. RELU is considered one of best performing general activation funcs
        #. Sigmoid == logistic function
            * Used early in ML lit, now fallen out of use unless want a prob.


#. 6.1.5 - Choosing the best activation function
    a) Generic 'Rules' (used very loosely)  about activation functions :
        #. Are nonlinear
            * Repeated application of $(w \times x + b)$ w/o an activation func
              results in an similar (affine) linear  form.
            * Non-linearity allows approximating more complex functions.

        #. Are differentiable
            * So gradients can be computed through them.
            * Point discontinuities are fine

        #. Have at least one sensitive range
            * Non-trivial changes in input results in non-trivial changes in output
            * Necessary for training
    
        #. Many have insensitive (or saturated) range where changes to input
           results in little or no change in output
            * E.g. hardtanh could be used to make a piecewise-linear approx of
                   funcs

        #. Often func has a lower bound  that is approached (or met) as input goes
           to negative infinity

        #. A similar-but-inverse upper bound for positive infinity

    #) W/o above characteristics, networks become either linear models or difficult
       to train

    #) Powerful mechanism
        a) Different units will respond to different ranges for the same inputs
        b) The errors associated w/ those inputs will primarily affect the neurons
           operating in the sensitive range, not impacting others outside of it
        c) b/c derivatives are close to '1' in sensitive range, estimating 
           params of linear transformation in that range will look like linear fits
    #) QUESTIONS :
        #. Why the non-linear function / activation applied to neuron?
            * ANSWERED above
        #. In figure 6.3, where is the 'bias'
            * ANSWERED the neuron contains both weights and biases
        #. Fig 6.5 : Are 'hard' activation functions, described as disconinuous?
            * ANSWERED
    #) Meeting 
        #. Think of AI as a 'team mate', not as a tool

#. 6.1.6 - What learning means for a neural network 
    a) Why NN are attractive
        #. Saves us from worrying about the exact function that represents the data
        #. Universal approximator and method to estimate params
        #. Deep neural networks, on the other hand, are families of functions that
           have the ability to approximate a wide range of input/output
           relationships without necessarily requiring us to come up with an
           explanatory model of a phenomenon.
        #. Problems
            * In a way, we’re renouncing an explanation in exchange for the
              possibility of tackling increasingly complicated problems. 
            * In another way, we sometimes lack the ability, information, or
              computational resources to build an explicit model of what we’re
              presented with, so data-driven methods are our only way forward.
    #) ![Fig 6.6 - Composing multiple linear units and tanh activation functions to produce nonlinear output\label{fig6.6}](figs/fig_6.6.png)
    #) 
       
#. 6.2 - The PyTorch nn module 
    a) First step, replace our linear model w/ a neural network unit
        #. Stupid thing to do, but pedogically motivated
    #) torch.nn
        #. \emph{modules} : building blocks to create NN architecture 
            * Called \emph{layers} in other frameworks
        #. Derived from \text{nn.Module} base class
        #. A module can have one or more \text{Parameter} instances as attributes, 
        #. A module can have one or more submodules as attributes
        #. \emph{NOTE} : submodules must be top-level attributes, not buried
                         inside lists or dicts
            * See \text{nn.ModuleList} and \text{nn.ModuleDict}

#. 6.2.1 - Using __call__ rather than forward 
    a) See : code/p1ch6/1_neural_networks.py
    #) For nn.Module, there are two functions, .__call__() and .forward()
        #. __call__() : does some setup / overhead, then calls .forward()
        #. forward() : will create silent errors


#. 6.2.2 - Returning to the linear model
    a) ![Fig 6.7 - Three RGB images batched together and fed into a NN. The output is a batch of three vectors of size 4output\label{fig6.7}](figs/fig_6.7.png)
    #) Optimizing Batches
        #. Want to batch b/c it will saturate GPU resources
        #. Some models use statistical information about the batch as a whole to 
           achieve better accuracy

    #) He is going through code/p1ch6/1_neural_networks.py in a non-squential fashion
    #) STOPPED on p157

    #) QUESTION : 
        1. Why does the bias PRINT differently than weight?  They are both tensors
           a tensor?  Aren't we computing a gradient for the backward pass?
        2. In Fig 6.7, I don't understand how it is a batch of three vectors of
           size 4?  Maybe they mean of dimension 4?  I can belive that, rather I'd
           think that it would be 128(x) \times 128(y) \times 3(colors) x 3(images)
            * I think the


#. 6.3.1 - Replacing the linear model 
    a) ![Fig 6.8 - Our simplest neural network in two views. Left: Beginner's version, Right: Higher-level version\label{fig6.8}](figs/fig_6.8.png)


#. 6.3.3 - Comparing to the linear model
    a) ![Fig 6.9 - The plot of our neural network model, with input data (circles) and model output (Xs). The continuous line shows behavior between samples.\label{fig6.9}](figs/fig_6.9.png)

#. 6.5 - Exercises
    a) See : exercises/ch6/ex6_1.py
    #) Responses :
        ANSWERS :
         1a : Increasing number of neurons seems to make the output more linear when
              the learning rate is 10^{-3}.  When the learning rate is higher, it
              seems to do an incredibly TERRIBLE job of fitting, but the fit is a
              line.
  
         1b : I was unable to get the model to OBVIOUSLY overfit the data.  I'm a bit
              confused by that b/c I figured that using 1000 neurons, would be like
              fitting w/ an N'th order polynomial.



#. TO DO :
    #) Derive how logic would work for pytorch to do back propagation
    #) 20260904 - test if params.grad.zero_() sets it to zero for ALL leafs
    #) 20260925 - how do we get an address / pointer to the back propogation 
                  graph


Chapter 7 : Telling birds from airplanes : Learning from images
=============================================
1. Intro
    a) So far, only have done simple regression model of one input and one output
        #. 'Yawn'
#. 7.1 : A dataset of tiny images 165
    a) Datasets
        #. MNIST 
            * handwritten digit-recognition dataset
        #. CIFAR-10 : 
            * 60000 - tiny 32 x 32 color RGB images
            * 10 classes - integer
                + airplane (0), automobile (1), bird (2), cat (3), deer (4),
                  dog (5), frog (6), horse (7), ship (8), truck (9)
            & CIFAR = Canadian Institute for Advanced Research

#. 7.1.1 : Downloading CIFAR-10
    a) Downloaded from : https://cave.cs.toronto.edu/kriz/cifar.html

#. Hyperparameters
    a) e.g. batch size, learning rate

#. QUESTIONS
    a) Are minibatches created with or without replacement?

#. SKIMMED up to p 188


Downloading CIFAR-10 166 The Dataset class 166
Dataset transforms 168 Normalizing data 170
#. Distinguishing birds from airplanes 172
Building the dataset 173 A fully connected model 174
Output of a classifier 175 Representing the output as
probabilities 176 A loss for classifying 180 Training the


Chapter 8 : Using convolutions to generalize
=============================================
1. The case for convolutions 194
What convolutions do 194
#. Convolutions in action 196
Padding the boundary 198 Detecting features with
convolutions 200 Looking further with depth and pooling 202
Putting it all together for our network 205
#. Subclassing nn.Module 207
Our network as an nn.Module 208 How PyTorch keeps track of
parameters and submodules 209 The functional API 210
#. Training our convnet 212
Measuring accuracy 214 Saving and loading our model 214
Training on the GPU 215
#. Model design 217
Adding memory capacity: Width 218 Helping our model to
converge and generalize: Regularization 219 Going deeper to
learn more complex structures: Depth 223 Comparing the designs


Chapter 9 : Using PyTorch to fight cancer
=============================================
1. Introduction to the use case 236
#. Preparing for a large-scale project 237
#. What is a CT scan, exactly? 238
#. The project: An end-to-end detector for lung cancer Why can’t we just throw data at a neural network until it
works? 245 What is a nodule? 249 Our data source:
The LUNA Grand Challenge 251 Downloading the LUNA


Chapter 10 : Combining data sources into a unified dataset
=============================================
1. Raw CT data files 256
#. Parsing LUNA’s annotation data 256
Training and validation sets 258 Unifying our annotation and
candidate data 259
#. Loading individual CT scans 262
Hounsfield Units 264
#. Locating a nodule using the patient coordinate system The patient coordinate system 265 CT scan shape and
voxel sizes 267 Converting between millimeters and voxel
addresses 268 Extracting a nodule from a CT scan 270
#. A straightforward dataset implementation 271
Caching candidate arrays with the getCtRawCandidate
function 274 Constructing our dataset in LunaDataset
.__init__ 275 A training/validation split 275 Rendering


Chapter 11 : Training a classificaiton model to detect suspected tumors
=============================================
1. Training a classification model to detect suspected tumors 11.1 A foundational model and training loop 280
#. The main entry point for our application 282
#. Pretraining setup and initialization 284
Initializing the model and optimizer 285 Care and feeding of
data loaders 287
#. Our first-pass neural network design 289
The core convolutions 290 The full model 293
#. Training and validating the model 295
The computeBatchLoss function 297 The validation loop is
similar 299
#. Outputting performance metrics 300
The logMetrics function 301
#. Running the training script 304
Needed data for training 305 Interlude: The
enumerateWithEstimate function 306
#. Evaluating the model: Getting 99.7% correct means we’re
done, right? 308
#. Graphing training metrics with TensorBoard 309
Running TensorBoard 309 Adding TensorBoard support to the
metrics logging function 313
#. Why isn’t the model learning to detect nodules? 315


Chapter 12 : Improving training with metrics and augmentation 
=============================================
Improving training with metrics and augmentation 318
1. High-level plan for improvement 319
#. Good dogs vs. bad guys: False positives and false negatives 12.3 Graphing the positives and negatives 322
Recall is Roxie’s strength 324 Precision is Preston’s forte 326
Implementing precision and recall in logMetrics 327 Our
ultimate performance metric: The F1 score 328 How does our
model perform with our new metrics? 332
#. What does an ideal dataset look like? 334
Making the data look less like the actual and more like the “ideal” Contrasting training with a balanced LunaDataset to previous
runs 341 Recognizing the symptoms of overfitting 343
#. Revisiting the problem of overfitting 345
An overfit face-to-age prediction model 345
#. Preventing overfitting with data augmentation 346
Specific data augmentation techniques 347■ Seeing the
improvement from data augmentation 352


Chapter 13 : Using segmentation to find suspected nodules
=============================================
13 Using segmentation to find suspected nodules 357
1. Adding a second model to our project 358
#. Various types of segmentation 360
#. Semantic segmentation: Per-pixel classification 361
The U-Net architecture 364
#. Updating the model for segmentation 366
Adapting an off-the-shelf model to our project 367
#. Updating the dataset for segmentation 369
U-Net has very specific input size requirements 370 U-Net trade-
offs for 3D vs. 2D data 370 Building the ground truth
data 371 Implementing Luna2dSegmentationDataset 378
Designing our training and validation data 382 Implementing
TrainingLuna2dSegmentationDataset 383 Augmenting on the
GPU 384
#. Updating the training script for segmentation 386
Initializing our segmentation and augmentation models 387
Using the Adam optimizer 388 Dice loss 389 Getting images
into TensorBoard 392 Updating our metrics logging 396
Saving our model 397
#. Results 399


Chapter 14 : End-to-end nodule analysis and where to go next 
=============================================
1. Towards the finish line 405
#. Independence of the validation set 407
#. Bridging CT segmentation and nodule candidate
classification 408
Segmentation 410 Grouping voxels into nodule candidates 411
Did we find a nodule? Classification to reduce false positives 412
#. Quantitative validation 416
#. Predicting malignancy 417
Getting malignancy information 417 An area under the curve
baseline: Classifying by diameter 419 Reusing preexisting
weights: Fine-tuning 422 More output in TensorBoard 428
#. What we see when we diagnose 432
Training, validation, and test sets 433
#. What next? Additional sources of inspiration (and data) Preventing overfitting: Better regularization 434 Refined training
data 437 Competition results and research papers 438


Chapter 15 : Deploying to production 
=============================================
15 Deploying to production 445
1. Serving PyTorch models 446
Our model behind a Flask server 446 What we want from
deployment 448 Request batching 449
#. Exporting models 455
Interoperability beyond PyTorch with ONNX 455 PyTorch’s own
export: Tracing 456 Our server with a traced model 458
#. Interacting with the PyTorch JIT 458
What to expect from moving beyond classic Python/PyTorch 458
The dual nature of PyTorch as interface and backend 460
TorchScript 461 Scripting the gaps of traceability 464
#. LibTorch: PyTorch in C++ 465
Running JITed models from C++ 465 C++ from the start: The
C++ API 468
#. Going mobile 472
Improving efficiency: Model design and quantization 475
#. Emerging technology: Enterprise serving of PyTorch
models 476

