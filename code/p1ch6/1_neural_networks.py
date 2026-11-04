# Purpose :
#   Here we have two thermometers, one in known values (in Celcius) and the other
#   in unknown units.  It is important to note that the data t_c and t_u
#   are collected at the same points in time.
#
#   So basically, this model is providing the slope and offset of the 'unknown'
#   values.
#
#   Output of this code converges to : params = tensor([  5.3671, -17.3012])
#       Equation for converting Fareinheit to Celcius is
#        $$
#           T_{C}   &= (T_{F} - 32) \times \frac{5}{9} \\
#                   &= (T_{F} - 32) \times \frac{5}{9} \\
#                   &= \frac{5}{9} T_{F} - 17.7 \\
#        $$
#           #. Note that our final params are $[w,b] = [5.3671, -17.3012]$.
#           #. We need to divide our $w$ by 10 and we get close to $\frac{5}{9}$
#           #. w = 5/9 * 10 = 5.5
#
#
import numpy as np
import torch
import torch.optim as optim
from matplotlib import pyplot as plt

torch.set_printoptions(edgeitems=2, linewidth=75)
# 'Celcius' values
t_c = [0.5,  14.0, 15.0, 28.0, 11.0,  8.0,  3.0, -4.0,  6.0, 13.0, 21.0]
# 'Unknown' values
t_u = [35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4]

# Convert to torch tensor, 'unsqueeze' makes it like a column vector
# --> Q : is that the proper way to think of this?
# --> A : maybe? It is like adding an 'extra' dimension at axis 1
t_c = torch.tensor(t_c).unsqueeze(1)
t_u = torch.tensor(t_u).unsqueeze(1)

##########
##### Machinery for splitting into training and validation set #####
##########
n_samples = t_u.shape[0]
n_val = int(0.2 * n_samples)

shuffled_indices = torch.randperm(n_samples)

train_indices = shuffled_indices[:-n_val]
val_indices = shuffled_indices[-n_val:]

train_indices, val_indices
# Training data
t_u_train = t_u[train_indices]
t_c_train = t_c[train_indices]

# Validation data
t_u_val = t_u[val_indices]
t_c_val = t_c[val_indices]

# p120 - this is a cheap and easy way to have the values stay close to [-1,1]
#   --> e.g. think regularize / normalize
t_un_train = 0.1 * t_u_train
t_un_val = 0.1 * t_u_val
##########
##########


##################################################
#### Section : 6.2.1 - Now try using torch.nn ####
##################################################
import torch.nn as nn

# Three arguments
#   --> input size
#   --> output size
#   --> bias (True by default)
#
# If we used both barometric pressure and temperature as input, then
# this would be :
#       linear_model = nn.Linear(2, 1)
linear_model = nn.Linear(1, 1) # One input feature, one output feature
linear_model(t_un_val)

### B/c only 1 input and 1 output, only need 1 weight and 1 bias
print(f'\n\nlinear_model : ')
print(f'    weight = {linear_model.weight[0]}')
print(f'    bias = {linear_model.bias[0]}')
x = torch.ones(1)
print(f'    Prediction : linear_model({x}) = {linear_model(x)[0]}\n\n')

x = torch.ones(10, 1)
linear_model(x)

# Three arguments
#   --> input size
#   --> output size
#   --> bias (True by default)
#
# If we used both barometric pressure and temperature as input, then
# this would be :
#       linear_model = nn.Linear(2, 1)
linear_model = nn.Linear(1, 1)
# p156 - This method call replaces [params]
optimizer = optim.SGD(
    # In code/p1ch5/3_optimizers.py, we had to create the initial params
    # Now we can feed it nn.Module.parameters()
    linear_model.parameters(),
    lr=1e-2)
print(f'\n\np15? : Using our handwritten loss_fn()')
print(f'linear_model :')
print(f'    weight = {linear_model.weight[0]}')
print(f'    bias   = {linear_model.bias[0]}')
print(f'    params = ')
for param in linear_model.parameters():
    print(f'        {param[0]}')
#linear_model.parameters()
#print(list(linear_model.parameters()))

# Only real change is that we aren't explicitly passing `params` to model()
def training_loop(n_epochs, optimizer, model, loss_fn, t_u_train, t_u_val,
                  t_c_train, t_c_val):
    for epoch in range(1, n_epochs + 1):
        # Now model is passed in, instead of the individual params
        t_p_train = model(t_u_train)
        loss_train = loss_fn(t_p_train, t_c_train)
        t_p_val = model(t_u_val)

        loss_val = loss_fn(t_p_val, t_c_val)

        optimizer.zero_grad()
        loss_train.backward() # <2>
        optimizer.step()

        if epoch == 1 or epoch % 1000 == 0:
            print(f"    Epoch {epoch}, Training loss {loss_train.item():.4f},"
                  f" Validation loss {loss_val.item():.4f}")
def loss_fn(t_p, t_c):
    squared_diffs = (t_p - t_c)**2
    return squared_diffs.mean()


linear_model = nn.Linear(1, 1) # <1>
optimizer = optim.SGD(linear_model.parameters(), lr=1e-2)

training_loop(
    n_epochs = 3000,
    optimizer = optimizer,
    model = linear_model,
    loss_fn = loss_fn,
    t_u_train = t_un_train,
    t_u_val = t_un_val,
    t_c_train = t_c_train,
    t_c_val = t_c_val)

print(f'    FINAL :')
print(f'        weight = {linear_model.weight[0]}')
print(f'        bias   = {linear_model.bias[0]}')

##################################################
#### p157  : Replace our 'custom' loss_fn() w/ a predefined one from nn.MSELoss
##################################################
print(f'\n\np157 : Replace loss_fn() w/ nn.MSELoss()')
linear_model = nn.Linear(1, 1)
optimizer = optim.SGD(linear_model.parameters(), lr=1e-2)
training_loop(
    n_epochs = 3000,
    optimizer = optimizer,
    model = linear_model,
    loss_fn = nn.MSELoss(), # <1>
    t_u_train = t_un_train,
    t_u_val = t_un_val,
    t_c_train = t_c_train,
    t_c_val = t_c_val)

#print()
#print(linear_model.weight)
#print(linear_model.bias)
print(f'    FINAL :')
print(f'        weight = {linear_model.weight[0]}')
print(f'        bias   = {linear_model.bias[0]}')
print(f'NOTE : that this is almost IDENTICAL to the handwritten loss_fn()')


##################################################
#### Section 6.3.1 : Finally a neural network
##################################################
print(f'\n\nSection - 6.3.1 - 6.3.2')
# Neural Network :
#   --> Takes 1 input
#   --> 13 intermediate neurons
#   --> Pass through Tanh() activation
#   --> Combine 13 outputs
#   --> Generate 1 output
seq_model = nn.Sequential(
            # We chose 13 arbitrarily. We wanted a number
            # that was a different size from the other
            # tensor shapes we have floating around.
            nn.Linear(1, 13),
            nn.Tanh(),
            # This 13 must match the first size, however.
            nn.Linear(13, 1))
print(f'    seq_model :')
print(f'        {seq_model[0]}')
print(f'        {seq_model[1]}')
print(f'        {seq_model[2]}')
#print(seq_model)

# params
#   --> Tensors passed to optimizer
#   --> Grad is populated when model.backward() called
#   --> Values updated during optimizer.step()
print(f'\n    seq_model.parameters() :')
for param in seq_model.parameters():
    print(f'        {param.shape}')

#[param.shape for param in seq_model.parameters()]

### 3 layers, yields 4 params...makes sense
# --> Looks like 'named_parameters()' only has two 'named' params
# --> Why is the ordinal numbers go 0,2?
print(f'\n    seq_model.named_parameters() :')
for name, param in seq_model.named_parameters():
    print(f'        {name}, {param.shape}')


from collections import OrderedDict

print(f'\n\nseq_model w/ OrderedDict :')
seq_model = nn.Sequential(OrderedDict([
    ('hidden_linear', nn.Linear(1, 8)),
    ('hidden_activation', nn.Tanh()),
    ('output_linear', nn.Linear(8, 1))
]))

print(seq_model)
print(f'\n    seq_model.named_parameters() (w/ordered dict):')
for name, param in seq_model.named_parameters():
    #print(name, param.shape)
    print(f'        {name}, {param.shape}')
seq_model.output_linear.bias
optimizer = optim.SGD(seq_model.parameters(), lr=1e-3) # <1>
training_loop(
    n_epochs = 5000,
    optimizer = optimizer,
    model = seq_model,
    loss_fn = nn.MSELoss(),
    t_u_train = t_un_train,
    t_u_val = t_un_val,
    t_c_train = t_c_train,
    t_c_val = t_c_val)

print('    output', seq_model(t_un_val))
print('    answer', t_c_val)
print('    hidden', seq_model.hidden_linear.weight.grad)

t_range = torch.arange(20., 90.).unsqueeze(1)

fig = plt.figure()
plt.xlabel("Fahrenheit")
plt.ylabel("Celsius")
plt.plot(t_u.numpy(), t_c.numpy(), 'o')
plt.plot(t_range.numpy(), seq_model(0.1 * t_range).detach().numpy(), 'c-')
plt.plot(t_u.numpy(), seq_model(0.1 * t_u).detach().numpy(), 'kx')
plt.show()
# Exercises here!


#### This is
neuron_count = 1000
print(f'\n\nseq_model w/ {neuron_count} neurons:')

seq_model = nn.Sequential(OrderedDict([
    ('hidden_linear', nn.Linear(1, neuron_count)),
    ('hidden_activation', nn.Tanh()),
    ('output_linear', nn.Linear(neuron_count, 1))
]))

optimizer = optim.SGD(seq_model.parameters(), lr=1e-4)

training_loop(
    n_epochs = 5000,
    optimizer = optimizer,
    model = seq_model,
    loss_fn = nn.MSELoss(),
    t_u_train = t_un_train,
    t_u_val = t_un_val,
    t_c_train = t_c_train,
    t_c_val = t_c_val)

t_range = torch.arange(20., 90.).unsqueeze(1)

fig = plt.figure()
plt.xlabel("Fahrenheit")
plt.ylabel("Celsius")
plt.plot(t_u.numpy(), t_c.numpy(), 'o')
plt.plot(t_range.numpy(), seq_model(0.1 * t_range).detach().numpy(), 'c-')
plt.plot(t_u.numpy(), seq_model(0.1 * t_u).detach().numpy(), 'kx')
plt.show()
