start_epoch = 1
epochs = 100
clamp = 2.0

# optimizer
lr = 1e-5
betas = (0.5, 0.999)
gamma = 0.5
weight_decay = 1e-5

# input settings
message_weight = 10
stego_weight = 1
message_length = 64

# Train:
batch_size_train = 20
batchsize_valid = 1
cropsize = 128


# Data Path
TRAIN_PATH = 'test_data'
VAL_PATH = 'test_data'

# Saving checkpoints:
MODEL_PATH = 'save_weights/'

suffix = 'checkpoint.pt'
train_continue = True
diff = False