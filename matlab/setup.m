function setup()
%SETUP  Add the refactored source tree to the MATLAB/Octave path.
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root, 'src')));
addpath(genpath(fullfile(root, 'examples')));
addpath(fullfile(root, 'tests'));
end
