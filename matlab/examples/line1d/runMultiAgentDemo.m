%RUNMULTIAGENTDEMO  Optimise trajectories of N cooperating agents (centralised IPA).
%
%   3 agents, 8 targets (exampleParams), gradient descent with ipaGradient.
%   Run `setup` once first.  Set  headless = true  to skip
%   figures (e.g. in CI / Octave without display).

if ~exist('headless', 'var'), headless = false; end
if ~exist('numIter',  'var'), numIter  = 200;   end
if ~exist('animate', 'var'),  animate  = true;  end    % 1-D animation after the plots
if ~exist('videoFile', 'var'), videoFile = '';  end    % e.g. 'line.mp4' to record it (MATLAB only)

addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))));   % matlab/, for setup.m
setup;
P = exampleParams();                       % L, T, r, B, targets, A, R0
numAgn = 3;

%% Initial trajectories: each agent sweeps its own third of the targets
w0 = 0.5;  maxSwitch = 300;  pattern = 'sweep';   % stop at every target
edges = [min(P.tar), P.L/3, 2*P.L/3, max(P.tar)];
theta = zeros(numAgn, maxSwitch);  W = zeros(numAgn, maxSwitch);
for n = 1:numAgn
    [theta(n,:), W(n,:)] = initTrajectory(edges(n), edges(n+1), w0, maxSwitch, pattern, P.tar);
end
s0 = [0, P.L/2, P.L];
u0 = sign(theta(:,1)' - s0);

%% Optimise
opts = struct('iter', numIter, 'verbose', 1, ...
              'bounds', [min(P.tar), max(P.tar)]);
[theta, W, costHistory] = optimizeTrajectories(theta, W, P, s0, u0, opts);

%% Plot
if ~headless
    figure;
    subplot(2,1,1); hold on
    for x = find(P.A ~= 0) - 1
        plot([0 P.T], [x x], '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1);   % targets
    end
    for n = 1:numAgn
        plotAgentTrajectory(theta(n,:), W(n,:), s0(n), P.T, P.L, n);
    end
    hold off
    subplot(2,1,2); plotCostHistory(costHistory);
    if animate
        animateLine(P, {struct('name', sprintf('%d agents', numAgn), 'theta', theta, 'W', W, 's0', s0)}, 0.02, 15, videoFile);
    end
end
