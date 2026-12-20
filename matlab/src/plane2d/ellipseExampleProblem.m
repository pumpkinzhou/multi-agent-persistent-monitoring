function P = ellipseExampleProblem(T)
%ELLIPSEEXAMPLEPROBLEM  Two agents, eight targets on a 3 x 3 grid of spacing 5 without the centre,
%   A = 1.5, B = 10, R(0) = 15, r = 5, initial phases zero.  The centre
%   (10, 10) of the grid is left out.
if nargin < 1, T = 300; end
x = zeros(0, 2);
for py = [5 10 15]
    for px = [5 10 15]
        if ~(px == 10 && py == 10), x(end+1, :) = [px py]; end %#ok<AGROW>
    end
end
P = ellipseProblem(T, x, 1.5, 10, 15, 5, [0 0]);
end
