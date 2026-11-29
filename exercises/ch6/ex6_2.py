# The Question :
#   The third-hardest problem in physics is finding a proper wine to celebrate dis-
#   coveries. Load the wine data from chapter 4, and create a new model with the
#   appropriate number of input parameters.
#       a) How long does it take to train compared to the temperature data we have
#          been using?
#       b) Can you explain what factors contribute to the training times?
#       c) Can you get the loss to decrease while training on this dataset?
#       d) How would you go about graphing this dataset?
#
#
# The Answer :
#   We want to build a model that predicts wine quality
#   --> Initiallya
#
import sys
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from collections import OrderedDict
from matplotlib import pyplot as plt


def main():
    """Loads the sacct .

    Args

        N/A

    Returns

    Raises

    """
    df = pd.read_csv('data/p1ch4/tabular-wine/winequality-white_sans_quotes.csv',
                      sep=';')

    torch.set_printoptions(edgeitems=2, linewidth=75)
    # 'Celcius' values
    # t_c = [0.5,  14.0, 15.0, 28.0, 11.0,  8.0,  3.0, -4.0,  6.0, 13.0, 21.0]
    # 'Unknown' values
    # t_u = [35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4]

    # Convert to torch tensor, 'unsqueeze' makes it like a column vector
    # --> Q : is that the proper way to think of this?
    # --> A : maybe? It is like adding an 'extra' dimension at axis 1
    # t_c = torch.tensor(t_c).unsqueeze(1)
    # t_u = torch.tensor(t_u).unsqueeze(1)

    ##########
    ##### Machinery for splitting into training and validation set #####
    ##########
    # n_samples = t_u.shape[0]
    # n_val = int(0.2 * n_samples)

    # shuffled_indices = torch.randperm(n_samples)

    # train_indices = shuffled_indices[:-n_val]
    # val_indices = shuffled_indices[-n_val:]

    # train_indices, val_indices
    # Training data
    # t_u_train = t_u[train_indices]
    # t_c_train = t_c[train_indices]

    # Validation data
    # t_u_val = t_u[val_indices]
    # t_c_val = t_c[val_indices]

    # p120 - this is a cheap and easy way to have the values stay close to [-1,1]
    #   --> e.g. think regularize / normalize
    # t_un_train = 0.1 * t_u_train
    # t_un_val = 0.1 * t_u_val
    ##########
    ##########


    # Only real change is that we aren't explicitly passing `params` to model()
    #def training_loop(n_epochs, optimizer, model, loss_fn, t_u_train, t_u_val,
    #                  t_c_train, t_c_val):
    #    for epoch in range(1, n_epochs + 1):
    #        # Now model is passed in, instead of the individual params
    #        t_p_train = model(t_u_train)
    #        loss_train = loss_fn(t_p_train, t_c_train)
    #        t_p_val = model(t_u_val)

    #        loss_val = loss_fn(t_p_val, t_c_val)

    #        optimizer.zero_grad()
    #        loss_train.backward() # <2>
    #        optimizer.step()

    #        #if epoch == 1 or epoch % 1000 == 0:
    #        #    print(f"    Epoch {epoch}, Training loss {loss_train.item():.4f},"
    #        #          f" Validation loss {loss_val.item():.4f}")

    #    return loss_val.item()

    #####
    ##n = 1000
    ##maxneuron = 1000
    ##neuronL = [1,2,3,4,5,6,7,8,9,10,15,20,25,30,40,50,60,70,80,90,100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,950,1000]
    #neuronL = [1,2,3,5,10,20,50,100,200,400,800,1000]
    #lrL     = [0.01,0.001,10**-4,10**-5,10**-6]
    #data = np.zeros([2,len(neuronL)])

    #print(f'nneurons : loss')
    #for lridx in range(len(lrL)):
    #    i = 0
    #    j = 0
    #    lr = lrL[lridx]
    #    print(f'\n\nLearning Rate = {lr}')
    #    fig = plt.figure()
    #    gs = fig.add_gridspec(4,3)

    #    for nidx in range(len(neuronL)):
    #        nneuron = neuronL[nidx]

    #        seq_model = nn.Sequential(OrderedDict([
    #            ('hidden_linear', nn.Linear(1, nneuron)),
    #            ('hidden_activation', nn.Tanh()),
    #            ('output_linear', nn.Linear(nneuron, 1))
    #        ]))

    #        #optimizer = optim.SGD(seq_model.parameters(), lr=1e-3)
    #        optimizer = optim.SGD(seq_model.parameters(), lr=lr)

    #        loss_val = training_loop(
    #            n_epochs = 5000,
    #            optimizer = optimizer,
    #            model = seq_model,
    #            loss_fn = nn.MSELoss(),
    #            t_u_train = t_un_train,
    #            t_u_val = t_un_val,
    #            t_c_train = t_c_train,
    #            t_c_val = t_c_val)

    #        t_range = torch.arange(20., 90.).unsqueeze(1)
    #        print(f'{nneuron} : {loss_val:.2f}')
    #        #data[0,nidx] = nneuron
    #        #data[1,nidx] = loss_val

    #        #### Need to print out plots for each in this loop
    #        ax = fig.add_subplot(gs[i,j])
    #        #ax.plot(data[0,:], data[1,:], 'o-')
    #        ax.plot(t_range.numpy(), seq_model(0.1 * t_range).detach().numpy(), 'c-')
    #        ax.plot(t_u.numpy(), t_c.numpy(), 'kx')
    #        ax.set_xlabel("Farenheit")
    #        ax.set_ylabel("Celcius")
    #        ax.set_ylim(-5, 35)
    #        ax.set_title(f'neuron = {nneuron}, loss = {loss_val:.1f}')

    #        print(f'{i} {j}')
    #        i += 1
    #        if i / 3 > 1.0 :
    #            i = 0
    #            j = j + 1

    #    fig.tight_layout(pad=0.250)
    #    fig.suptitle(f'Learning rate = {lr}')
    #    plt.show()
    #    fig.savefig(f'exercises/ch6/ex6_1_{lr}.png', dpi=200)
    #    plt.clf()
    sys.exit(0)


if __name__ == '__main__':
    main()
