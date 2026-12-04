# The Question :
#   The third-hardest problem in physics is finding a proper wine to celebrate dis-
#   coveries. Load the wine data from chapter 4, and create a new model with the
#   appropriate number of input parameters.
#       a) How long does it take to train compared to the temperature data we have
#          been using?
#           #. ANSWER :
#               * This code :
#                   (envisify) mbp24.local: deep_learning_with_pytorch $ time python exercises/ch6/ex6_2.py
#                   Epoch 1, Training loss 36.0325, Validation loss 35.5908
#                   Epoch 1000, Training loss 0.7802, Validation loss 0.7988
#                   Epoch 2000, Training loss 0.7800, Validation loss 0.7991
#                   Epoch 3000, Training loss 0.7799, Validation loss 0.7993
#                   Epoch 4000, Training loss 0.7798, Validation loss 0.7992
#                   Epoch 5000, Training loss 0.7797, Validation loss 0.7991
#                   10 : 0.80
#
#                   real    0m6.554s
#                   user    0m23.402s
#                   sys    0m12.997s
#               * Temperature code (set nneuronL = [10], lrL = [0.001]):
#                   (envisify) mbp24.local: deep_learning_with_pytorch $ time python exercises/ch6/ex6_1.py
#                   nneurons : loss
#
#
#                   Learning Rate = 0.001
#                   10 : 7.09
#                   0 0
#
#                   real    0m4.363s
#                   user    0m5.019s
#                   sys    0m2.038s
#               * Takes about 50% longer...not surpising b/c more inputs for the NN
#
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

# Only real change is that we aren't explicitly passing `params` to model()
def training_loop(n_epochs, optimizer, model, loss_fn, xtrain, ytrain,
                  xtest, ytest):
    for epoch in range(1, n_epochs + 1):
        # Now model is passed in, instead of the individual params
        ypred = model(xtrain)
        # Compare prediction w/ ACTUAL value
        loss_train = loss_fn(ypred, ytrain)

        ### I'm not sure what this part does...
        # --> Ahh, this is just to test the convergence if it is getting 'better'
        # --> This is the VALIDATION
        ytestpred = model(xtest)
        loss_val = loss_fn(ytestpred, ytest)
        if epoch == 1 or epoch % 1000 == 0:
            print(f"    Epoch {epoch}, Training loss {loss_train.item():.4f},"
                  f" Validation loss {loss_val.item():.4f}")

        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

    return loss_val.item()


def main():
    """Loads the sacct .

    Args

        N/A

    Returns

    Raises

    """
    df = pd.read_csv('data/p1ch4/tabular-wine/winequality-white_sans_quotes.csv',
                      sep=';')
    trainratio = 0.8
    torch.set_printoptions(edgeitems=2, linewidth=75)
    #### Unclear if these are deep copies of df or if these are more like pointers
    # --> These are actually deep copies...
    # --> Try test.loc[3, 'fixed_acidity'] = 42 ... then compare w/ df.
    train = df.sample(frac=trainratio, random_state=42)
    test = df.drop(train.index)

    ### Let's do a sanity check..scales as O(N^2)
    # Are test.index in train.index?
    for idx in test.index:
        if idx in train.index:
            raise ValueError(f'ERROR!!! test {idx} found in train.index..this is '
                              'unexpected')
        # Ensure it is df.index
        if idx not in df.index:
            raise ValueError(f'ERROR!!! test {idx} NOT found in df.index..this is '
                              'unexpected')
    # Are train.index in test.index ?
    for idx in train.index:
        if idx in test.index:
            raise ValueError(f'ERROR!!! train {idx} found in test.index..this is '
                              'unexpected')
        # Ensure it is df.index
        if idx not in df.index:
            raise ValueError(f'ERROR!!! train {idx} NOT found in df.index..this is '
                              'unexpected')

    nneuron = 10
    lr = 1e-3
    xtrain = torch.tensor(train.drop('quality', axis=1).to_numpy(dtype=np.float32))
    ytrain = torch.tensor(train['quality'].to_numpy(dtype=np.float32)).unsqueeze(1)

    xtest = torch.tensor(test.drop('quality', axis=1).to_numpy(dtype=np.float32))
    ytest = torch.tensor(test['quality'].to_numpy(dtype=np.float32)).unsqueeze(1)
    ncols = xtest.shape[1]

    seq_model = nn.Sequential(OrderedDict([
        # ncols x nneuron b/c ncols of input data..
        ('hidden_linear', nn.Linear(ncols, nneuron)),
        ('hidden_activation', nn.Tanh()),
        # '1' b/c only predicting one quantity.. quality
        ('output_linear', nn.Linear(nneuron, 1))
    ]))

    #optimizer = optim.SGD(seq_model.parameters(), lr=1e-3)
    optimizer = optim.SGD(seq_model.parameters(), lr=lr)
    loss_val = training_loop(
        n_epochs = 5000,
        optimizer = optimizer,
        model = seq_model,
        loss_fn = nn.MSELoss(),
        xtrain = xtrain,
        ytrain = ytrain,
        xtest = xtest,
        ytest = ytest)

    print(f'{nneuron} : {loss_val:.2f}')

    #### Need to print out plots for each in this loop
    ##ax = fig.add_subplot(gs[i,j])
    ###ax.plot(data[0,:], data[1,:], 'o-')
    ##ax.plot(t_range.numpy(), seq_model(0.1 * t_range).detach().numpy(), 'c-')
    ##ax.plot(t_u.numpy(), t_c.numpy(), 'kx')
    ##ax.set_xlabel("Farenheit")
    ##ax.set_ylabel("Celcius")
    ##ax.set_ylim(-5, 35)
    ##ax.set_title(f'neuron = {nneuron}, loss = {loss_val:.1f}')

    ##print(f'{i} {j}')
    ##i += 1
    ##if i / 3 > 1.0 :
    ##    i = 0
    ##    j = j + 1

    #    fig.tight_layout(pad=0.250)
    #    fig.suptitle(f'Learning rate = {lr}')
    #    plt.show()
    #    fig.savefig(f'exercises/ch6/ex6_1_{lr}.png', dpi=200)
    #    plt.clf()
    sys.exit(0)


if __name__ == '__main__':
    main()
