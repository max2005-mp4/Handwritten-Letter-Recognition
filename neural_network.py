import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))
def activation(x,W,b):
    z=np.matmul(W,x)+b
    return sigmoid(z)
def neural_network(x,W_list,b_list):
    activation_list={0:x}             
    for i in range(0,len(W_list)):
        if i==len(W_list)-1:
            W=W_list[i]
            b=b_list[i]
            x=softmax(np.matmul(W,x)+b)
            activation_list[i+1]=x
        else:
            W=W_list[i]
            b=b_list[i]
            x=activation(x,W,b)
            activation_list[i+1]=x
    return x, activation_list
def delta_output(a,y):
    delta=(a-y)
    return delta
def delta_hidden(W,delta_next,a):
    delta_l=np.matmul(W.T,delta_next)*a*(1-a)
    return delta_l
def gradient_W(delta_l, a_previous):
    m = a_previous.shape[1]
    return np.matmul(delta_l, a_previous.T) / m
def gradient_b(delta_l):
    return np.mean(delta_l, axis=1, keepdims=True)
def update_layer(W, b, grad_W, grad_b, eta):
    W_new=W-eta*grad_W
    b_new=b-eta*grad_b
    return W_new,b_new
def softmax(z):
    z = z - np.max(z, axis=0, keepdims=True)
    z = np.exp(z)  
    return z / np.sum(z, axis=0, keepdims=True)
def cost_function(y_pred, y):
    epsilon = 1e-12
    m = y.shape[1]
    return -np.sum(y * np.log(y_pred + epsilon)) / m  #C=-sum(yi*log(y_pred,i))   /  log(0)=Error
def backpropagation(input,W_list,b_list,eta,y):
    delta_list = {}
    output,activation_list=neural_network(input,W_list,b_list)
    delta_list[len(W_list)]=delta_output(output,y)   
    for i in range(1,len(W_list)): 
        delta_list[len(W_list)-(i)]=delta_hidden(W_list[len(W_list)-(i)],delta_list[len(W_list)-(i-1)],activation_list[len(activation_list)-(i+1)])
        
    Grad_W_list=[]
    Grad_b_list=[]

    for i in range(0,len(W_list)):    
        Grad_W_list.append(gradient_W(delta_list[i+1],activation_list[i]))
        Grad_b_list.append(gradient_b(delta_list[i+1]))

    for i in range(0,len(Grad_W_list)): 
        W_new,b_new=update_layer(W_list[i], b_list[i], Grad_W_list[i], Grad_b_list[i], eta)
        W_list[i]=W_new
        b_list[i]=b_new

    return W_list,b_list

def accuracy(y_pred, y):

    predictions = np.argmax(y_pred, axis=0)
    labels = np.argmax(y, axis=0)

    return np.mean(predictions==labels)

def confusion_matrix(output,Y_test):
    DIM=Y_test.shape[0]
    matrix=np.zeros((DIM,DIM),dtype=int)  #asse verticale->classi, asse orizzontale->predizioni
    norm_matrix=np.zeros((DIM,DIM),dtype=float)
    for i in range(Y_test.shape[1]):
        prediction=np.argmax(output[:,i:i+1])
        etichette = np.argmax(Y_test[:,i:i+1])
        matrix[etichette][prediction]+=1
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            norm_matrix[i][j]=np.round(matrix[i][j]/(np.sum(matrix[i,:])),2)
    return matrix, norm_matrix
