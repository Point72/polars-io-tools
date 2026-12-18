"""Code that runs only on older Polars versions.

Each module here sits behind one flag of ``polars_io_tools._compat`` and is imported only where that flag is checked.
The docstring of each module names its flag and the Polars version from which the module can be deleted.
"""
