from .utils import *
import dill as pickle
import gzip
import json
from pathlib import Path

def find_files(start_dir, file_extension, prefix=None, full_path=True):
    """
    Find files in a directory that start with a given prefix and have a given extension.
    The function traverses across all subdirectories of the start_dir. 

    Parameters
    ----------
    start_dir : str
        The directory in which to start the search.
    file_extension : str
        The extension that the files must have.
    prefix : str, None
        The prefix that the files must start with.
        If None, the files can start with any prefix.
    full_path : bool
        If True, the function returns the full path to the files.
        If False, the function returns only the filenames.

    Returns
    -------
    list
        A list of paths to the files that match the given criteria.
    """

    matching_files = []

    for dirpath, _, filenames in os.walk(start_dir):
        for filename in filenames:
            if(prefix):
                if filename.startswith(prefix) and fnmatch.fnmatch(filename, f"*.{file_extension}"):
                    if(full_path):
                        full_path = os.path.join(dirpath, filename)
                        matching_files.append(full_path)
                    else:
                        matching_files.append(filename)
            else:
                if fnmatch.fnmatch(filename, f"*.{file_extension}"):
                    if(full_path):
                        full_path = os.path.join(dirpath, filename)
                        matching_files.append(full_path)
                    else:
                        matching_files.append(filename)
    
    return matching_files

def save_pickle(data, file_name, compress=False, create_dir=False):
    """
    Save data to a pickle file.

    Parameters
    ----------
    data
        The data to be saved.
    file_name : str
        The name of the file along with the path where the data will be saved.
    compress : bool, False
        If True, the file will be compressed using gzip.
        Filename should end in .gz if compress is True and .p otherwise.
        Compressed files take less space but require more time to read/write.
    create_dir : bool, False
        If True, the function will create the directory if it does not exist.
    """

    if create_dir:
        file_path = Path(file_name)
        file_path.parent.mkdir(parents=True, exist_ok=True)

    if compress:
        with gzip.open(file_name, 'wb') as file:
            pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(file_name, 'wb') as file:
            pickle.dump(data, file)

def load_pickle(file_name, compressed=False):
    """
    Load a pickle file.
    
    Parameters
    ----------
    file_name : str
        The name of the file along with the path from which the data will be loaded.
    compressed : bool, False
        If True, the file is expected to be compressed using gzip.
    
    Returns
    -------
    data : object
        The data loaded from the pickle file.
    """

    if compressed:
        with gzip.open(file_name, 'rb') as file:
            data = pickle.load(file)
    else:
        with open(file_name, 'rb') as file:
            data = pickle.load(file)

    return data

def size_of_object(obj):
    """
    Get the size of an object in megabytes.

    Parameters
    ----------
    obj : object
        The object whose size is to be determined.

    Returns
    -------
    size : int
        The size of the object in megabytes.
    """

    size_bytes = sys.getsizeof(obj)
    size_mb = size_bytes / (1024 * 1024)
    return size_mb

def save_nc(data, file_name, compress=False):
    """"
    Save xarray Dataset to a NetCDF file with optional compression.

    Parameters
    ----------
    data : xarray.Dataset
        The xarray Dataset to be saved.
    file_name : str
        The name of the output NetCDF file, with extension .nc
    compress : bool, False
        If True, the file will be compressed using zlib.
    """

    if compress:
        comp = dict(zlib=True, complevel=5)
        encoding = {var: comp for var in data.data_vars}
        data.to_netcdf(file_name, encoding=encoding)
    else:
        data.to_netcdf(file_name)

def load_nc(file_name):
    """
    Load an xarray Dataset from a NetCDF file.

    Parameters
    ----------
    file_name : str
        The name of the input NetCDF file, with extension .nc

    Returns
    -------
    xarray.Dataset
        The loaded xarray Dataset.
    """

    return xr.load_dataset(file_name)

def save_json(data, file_name, indent=None):
    """
    Save data to a JSON file.

    Parameters
    ----------
    data : dict
        The data to be saved.
    file_name : str
        The name of the output JSON file, with extension .json
    indent : int, None
        The number of spaces to use for indentation in the JSON file.
        If None, the JSON file will be compact with no extra spaces.
    """

    with open(file_name, 'w') as file:
        json.dump(data, file, indent=indent)

def load_json(file_name):
    """
    Load a JSON file.

    Parameters
    ----------
    file_name : str
        The name of the input JSON file, with extension .json

    Returns
    -------
    dict
        The loaded JSON data as a dictionary.
    """

    with open(file_name, 'r') as file:
        data = json.load(file)
    
    return data