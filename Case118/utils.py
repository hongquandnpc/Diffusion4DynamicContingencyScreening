from abc import ABC, abstractmethod
import pandas as pd
import torch

"""
Construct a class of rebuilding a dataset from a sparse-made dataset.
"""
class AbstractDatasetRebuilder(ABC):
    def __init__(self, sparse_dataset):
        self.sparse_dataset = sparse_dataset

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def get_info(self):
        pass

    @abstractmethod
    def split_IO(self):
        pass

    @abstractmethod
    def rebuild(self):
        pass

class TrainingRebuilder(AbstractDatasetRebuilder):
    def __init__(self, sparse_dataset):
        super().__init__(sparse_dataset)

        assert isinstance(sparse_dataset, pd.DataFrame), "sparse_dataset must be a pandas DataFrame."
        self.df = sparse_dataset

    def __len__(self):
        # Drop the first row containing metadata
        return len(self.df.drop(index=0).reset_index(drop=True)) // 3

    def get_info(self):
        # Load the data from the sparse dataset
        [N_bus, N_gen, N_branch, BASE_KV, *mat_size] = self.df.to_numpy()[0, 0:14]
        N_bus = int(N_bus)      # Number of buses
        N_gen = int(N_gen)      # Number of generators
        N_branch = int(N_branch)  # Number of branches
        return N_bus, N_gen, N_branch, BASE_KV, *mat_size

    def split_IO(self):
        # Split the input and target from the sparse dataset
        target = self.df.iloc[:, -1:]   # Lambda values as output
        input = self.df.drop(columns=self.df.columns[-1])  # P_matrix_base Q_matrix_base branch_status_matrix_base P_matrix_Critic Q_matrix_critic branch_status_matrix_conting

        # Drop the first row containing metadata
        input = input.drop(index=0).reset_index(drop=True).values
        target = target.drop(index=0).reset_index(drop=True).values

        return input, target

    def rebuild(self):
        # Rebuild the dataset from the sparse dataset
        N_bus, N_gen, N_branch, BASE_KV, *mat_size = self.get_info()
        P_base_size, Q_base_size, branch_status_base_size, P_critic_size, Q_critic_size, branch_status_critic_size = mat_size
        input, target = self.split_IO()
        num_samples = self.__len__()

        # Reshape input from (num_samples*3, _) to (num_samples, 3, _)
        input = input.reshape((num_samples, 3, -1)) 
        target = target.reshape((num_samples, 3, -1)).mean(axis=1)  # Average the 3 lambda values to get a single target value per sample with a same shape of input

        # Create placeholders for rebuilt samples
        Pbase_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Qbase_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        branch__base_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Pcritic_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Qcritic_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        branch_critic_rebuilt = torch.zeros((num_samples, N_bus, N_bus))

        for spl in range(num_samples):
            
            # Indicate a distant coordinate
            distant_coord = 0
            
            # Rebuild P_matrix_base
            for x in range(0, int(P_base_size)):
                # Convert 1-based index in Matlab to 0-based Python index by subtracting 1 in coordinate values
                Pbase_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1 , int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Pbase[sample, row, col] = value [row, col, value] = input[sample, 0, x], input[sample, 1, x], input[sample, 2, x]: sparse representation of Pbase

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(P_base_size)

            # Rebuild Q_matrix_base
            for x in range(0, int(Q_base_size)):
                Qbase_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Qbase[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Q_base_size)

            # Rebuild branch_status_matrix_base
            for x in range(0, int(branch_status_base_size)):
                branch__base_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign branch_status_base[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(branch_status_base_size)

            # Rebuild P_matrix_critic
            for x in range(0, int(P_critic_size)):
                Pcritic_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Pcritic[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(P_critic_size)

            # Rebuild Q_matrix_critic
            for x in range(0, int(Q_critic_size)):
                Qcritic_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Qcritic[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Q_critic_size)

            # Rebuild branch_status_matrix_critic
            for x in range(0, int(branch_status_critic_size)):
                branch_critic_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign branch_status_critic[sample, row, col] = value

        return torch.stack([Pbase_rebuilt, Qbase_rebuilt, branch__base_rebuilt], dim=1), torch.stack([Pcritic_rebuilt, Qcritic_rebuilt, branch_critic_rebuilt], dim=1), torch.tensor(target)
        # Return shape: (num_samples, 3, N_bus, N_bus), (num_samples, 3, N_bus, N_bus), (num_samples, 1)

    def rebuild_with_GB(self):
        # Rebuild the dataset from the sparse dataset
        N_bus, N_gen, N_branch, BASE_KV, *mat_size = self.get_info()
        P_base_size, Q_base_size, Gb_size, Bb_size, branch_status_base_size, P_critic_size, Q_critic_size, Gctig_size, Bctig_size, branch_status_critic_size = mat_size
        input, target = self.split_IO()
        num_samples = self.__len__()

        # Reshape input from (num_samples*3, _) to (num_samples, 3, _)
        input = input.reshape((num_samples, 3, -1)) 
        target = target.reshape((num_samples, 3, -1)).mean(axis=1)  # Average the 3 lambda values to get a single target value per sample with a same shape of input

        # Create placeholders for rebuilt samples
        Pbase_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Qbase_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Gbase_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Bbase_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        branch__base_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Pcritic_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Qcritic_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Gcritic_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Bcritic_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        branch_critic_rebuilt = torch.zeros((num_samples, N_bus, N_bus))

        for spl in range(num_samples):
            
            # Indicate a distant coordinate
            distant_coord = 0
            
            # Rebuild P_matrix_base
            for x in range(0, int(P_base_size)):
                # Convert 1-based index in Matlab to 0-based Python index by subtracting 1 in coordinate values
                Pbase_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1 , int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Pbase[sample, row, col] = value [row, col, value] = input[sample, 0, x], input[sample, 1, x], input[sample, 2, x]: sparse representation of Pbase

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(P_base_size)

            # Rebuild Q_matrix_base
            for x in range(0, int(Q_base_size)):
                Qbase_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Qbase[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Q_base_size)

            # Rebuild G_matrix_base
            for x in range(0, int(Gb_size)):
                Gbase_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Gbase[sample, row, col] = value 
            
            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Gb_size)

            # Rebuild B_matrix_base
            for x in range(0, int(Bb_size)):
                Bbase_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Bbase[sample, row, col] = value
            
            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Bb_size)

            # Rebuild branch_status_matrix_base
            for x in range(0, int(branch_status_base_size)):
                branch__base_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign branch_status_base[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(branch_status_base_size)

            # Rebuild P_matrix_critic
            for x in range(0, int(P_critic_size)):
                Pcritic_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Pcritic[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(P_critic_size)

            # Rebuild Q_matrix_critic
            for x in range(0, int(Q_critic_size)):
                Qcritic_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Qcritic[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Q_critic_size)

            # Rebuild G_matrix_critic
            for x in range(0, int(Gctig_size)):
                Gcritic_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Gcritic[sample, row, col] = value
            
            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Gctig_size)

            # Rebuild B_matrix_critic
            for x in range(0, int(Bctig_size)):
                Bcritic_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Bcritic[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Bctig_size)

            # Rebuild branch_status_matrix_critic
            for x in range(0, int(branch_status_critic_size)):
                branch_critic_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign branch_status_critic[sample, row, col] = value

        return torch.stack([Pbase_rebuilt, Qbase_rebuilt, Gbase_rebuilt, Bbase_rebuilt, branch__base_rebuilt], dim=1), torch.stack([Pcritic_rebuilt, Qcritic_rebuilt, Gcritic_rebuilt, Bcritic_rebuilt, branch_critic_rebuilt], dim=1), torch.tensor(target)
        # Return shape: (num_samples, 4, N_bus, N_bus), (num_samples, 4, N_bus, N_bus), (num_samples, 1)


    def rebuild_test_lambda(self):
        # Rebuild from the test_lambda file which lists all possible lambda values for each sample in the sparse dataset
        N_bus, N_gen, N_branch, BASE_KV, *mat_size = self.get_info()
        P_base_size, Q_base_size, branch_status_base_size, *_ = mat_size

        # Get number of samples        
        num_samples = self.__len__()

        # Split the input [P_b Q_b branch_status] and target [lambda fr_bus to_bus | lambda fr_bus to_bus | ...] from the sparse dataset
        input = self.df.drop(columns=self.df.columns[int(P_base_size + Q_base_size + branch_status_base_size):])
        target = self.df.iloc[:, int(P_base_size + Q_base_size + branch_status_base_size):]   # Lambda values as output

        # Drop the first row containing metadata
        input = input.drop(index=0).reset_index(drop=True).values
        target = target.drop(index=0).reset_index(drop=True).values


        # Reshape input from (num_samples*3, _) to (num_samples, 3, _)
        input = input.reshape((num_samples, 3, -1)) 
        target = target.reshape((num_samples, 3, -1)).mean(axis=1)  # Average the 3 lambda values to get a single target value per sample with a same shape of input

        # Create placeholders for rebuilt samples
        Pbase_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        Qbase_rebuilt = torch.zeros((num_samples, N_bus, N_bus))
        branch__base_rebuilt = torch.zeros((num_samples, N_bus, N_bus))

        for spl in range(num_samples):
            
            # Indicate a distant coordinate
            distant_coord = 0
            
            # Rebuild P_matrix_base
            for x in range(0, int(P_base_size)):
                # Convert 1-based index in Matlab to 0-based Python index by subtracting 1 in coordinate values
                Pbase_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1 , int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Pbase[sample, row, col] = value [row, col, value] = input[sample, 0, x], input[sample, 1, x], input[sample, 2, x]: sparse representation of Pbase

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(P_base_size)

            # Rebuild Q_matrix_base
            for x in range(0, int(Q_base_size)):
                Qbase_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign Qbase[sample, row, col] = value

            # Accumulate the distant coordinate for next matrix
            distant_coord += int(Q_base_size)

            # Rebuild branch_status_matrix_base
            for x in range(0, int(branch_status_base_size)):
                branch__base_rebuilt[spl, int(input[spl, 0, x + distant_coord]) - 1, int(input[spl, 1, x + distant_coord]) - 1] = input[spl, 2, x + distant_coord]   # Assign branch_status_base[sample, row, col] = value

        return torch.stack([Pbase_rebuilt, Qbase_rebuilt, branch__base_rebuilt], dim=1), torch.tensor(target)
        # Return shape: (num_samples, 3, N_bus, N_bus), (num_samples, 3*(N_branch-N_diverged))


"""
Construct a class of dividing a big size tensor into smaller patches. 
"""
class AbstractTensorPatcher(ABC):
    def __init__(self, patch_size, stride):
        self.patch_size = patch_size
        self.stride = stride

    @abstractmethod
    def patch_tensor(self):
        pass

    @abstractmethod
    def reconstruct_tensor(self):
        pass

class TensorPatcher(AbstractTensorPatcher):
    def __init__(self, patch_size, stride):
        super().__init__(patch_size, stride)

    def patch_tensor(self, tensor):

        # Assert tensor is 4D: (batch_size, 1, height, width)
        assert len(tensor.shape) == 4 and tensor.shape[1] == 1, \
            "Input tensor must be 4D with shape (batch_size, 1, height, width)."

        # Extract patches from the tensor using unfold
        patches = tensor.unfold(2, self.patch_size, self.stride).unfold(3, self.patch_size, self.stride)
        # Reshape to (batch_size, num_patches, patch_size, patch_size)
        patches = patches.contiguous().view(tensor.size(0), -1, self.patch_size, self.patch_size)
        return patches

    def reconstruct_tensor(self, patches, output_size):
        # Reconstruct the original tensor from patches
        assert output_size is not None, \
            "Output size must be provided for tensor reconstruction."

        reconstructed = torch.zeros(output_size)

        for batch_idx in range(output_size[0]):
            patch_count = torch.zeros(output_size)

            # Permute patches to patch dimension first
            patch_per_batch = patches[batch_idx].unsqueeze(dim=0).permute(1, 0, 2, 3).contiguous()

            patch_idx = 0
            for i in range(0, output_size[2] - self.patch_size + 1, self.stride):
                for j in range(0, output_size[3] - self.patch_size + 1, self.stride):
                    reconstructed[batch_idx, :, i:i+self.patch_size, j:j+self.patch_size] += patch_per_batch[patch_idx]
                    patch_count[batch_idx, :, i:i+self.patch_size, j:j+self.patch_size] += 1
                    patch_idx += 1

            # Avoid division by zero
            patch_count[patch_count == 0] = 1
            reconstructed[batch_idx] /= patch_count[batch_idx]
        
        return reconstructed
    
# Construct a class of handling the indices of non-zero elements in the difference between generated samples and original samples, which is used for calculating the contingency loss in the training process.
class Handler():
    def __init__(self, N_bus):
        self.N_bus = N_bus

    def filter(self, X):

        # Obtain the current device
        device = X.device

        # Find the indices where the differences are non-zero
        indices_diff_X = torch.nonzero(X).to(device)

        # Append the indices as a shape of (id_sample, 0, 0) for a sample without non-zero element
        for id_sample in range(X.shape[0]):
            if not torch.any(X[id_sample]):
                indices_diff_X = torch.cat((indices_diff_X, torch.tensor([[id_sample, 0, 0]], dtype=torch.long).to(device)), dim=0)
                indices_diff_X = torch.cat((indices_diff_X, torch.tensor([[id_sample, 0, 0]], dtype=torch.long).to(device)), dim=0)
        # Sort the indices_diff_X following the first column
        indices_diff_X = indices_diff_X[indices_diff_X[:, 0].argsort()]

        # Remove the rows duplicated more than 2 times
        # Remove rows that have row[0] duplicated more than 2 times
        unique, counts = torch.unique(indices_diff_X[:, 0], return_counts=True)
        to_remove = unique[counts > 2]

        mask = torch.ones(indices_diff_X.shape[0], dtype=torch.bool).to(device)
        for val in to_remove:
            mask = mask & (indices_diff_X[:, 0] != val)

        indices_diff_X = indices_diff_X[mask]

        return indices_diff_X

    def reconstruct(self, indices_diff_X, org_brch_status):

        # Obtain the current device
        device = indices_diff_X.device

        gen_branch = org_brch_status.clone().to(device)

        for idx in indices_diff_X:
            id_sample, row, col = idx
            if row != col and row != 0 and col != 0:
                gen_branch[id_sample, row, col] = 0 if gen_branch[id_sample, row, col] == 1 else 0

        return gen_branch
        
