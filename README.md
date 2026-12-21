lesson 1
learned why we are using cyclegan and not ordinary gan and how the loss function is structured and why there are multiple loss functions combined and created l1 loss fn

lesson 2
verified my system and software versions and project structure alongwith the dataset download

lesson 3
used pathlib to get image paths and split them into train,eval,test (80:10:10) splits and do unpaired sampling as the dataset A and B have diff sizes

lesson 4
used pillow to load the image array and used matplotlib to display the image, made the pre/postprocess functions to make it float,normalized nchw tensors and used l1 loss fn (cycle consistency)

lesson 5
made a neuron using wx + b and dot prdt and made layer using matrix mult and broadcasting in numpy, learned why activation functions like relu,leaky relu,sigmoid,tanh are used and counting parameters

lesson 6
initialized weights and bias with random and w in a standard normal and using fan-in for variance scaling , made dense layer classes and mlp classes and forward function to do forward pass of the nn

lesson 7
learned the various loss functions like mse,mae,bce and their gradients, used central approximation to verify the gradients

lesson 8
implemented .backward() in my own mlp using numpy and ran tests against classic numerical gradient versions and it passed

lesson 9
implemented sgd, momentum, adam optimizers and the train function to train the model using a specific optimizer for epochs

lesson 10
learned how the modules and optimizers i made in numpy work in pytorch and ran tests between them and trained an xor model on it on the gpu

lesson 11
learned image interpolation techniques like nearest neighbor and bilinear and implemented the actual train and eval transforms to be used in the cyclegan in transforms and the unpaired image dataset sampling class in dataset, the data splits are saved in config json

lesson 12
learned what convolutions are implemented a version in numpy and ran it on the grumpify cat dataset to get feature maps, also what receptive fields are, how images are seen by the networks

lesson 13
made a fashion mnist classifier using pytorch with 3 layer convolutions and 2 layer max pool and relu and then flattened to linear model and used cross entropy loss with softmax in pytorch to get the probabilities and got 91% accuracy on validation dataset

lesson 14
learned how the second half of cnn architecture is where it upsamples, upsample convolution and transpose convolution, batch and instance normalization, residual blocks and how these different layers are stacked