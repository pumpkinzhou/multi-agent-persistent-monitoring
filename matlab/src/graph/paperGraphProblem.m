function P = paperGraphProblem(T)
%PAPERGRAPHPROBLEM  The IFAC 2017 example: 4 lines forming a grid, 8 targets (Fig. 3).
%
%   Line geometry from the authors' script (main_grid_4A_FreeTar.m): lines 1..4 run
%   (0,5)->(20,5), (15,0)->(15,20), (20,15)->(0,15), (5,20)->(5,0), so the target
%   sets are T1={1,2,3}, T2={3,4,5}, T3={5,6,7}, T4={7,8,1}.

if nargin < 1, T = 100; end
lines = [0 5 20 5; 15 0 15 20; 20 15 0 15; 5 20 5 0];
X = [6 6; 10 5; 15 5; 15 10; 16 14; 10 15; 5 15; 5 10];
P = graphProblem(lines, X, T, struct('A', 1, 'R0', 1, 'r', 2, 'B', 5));
end
