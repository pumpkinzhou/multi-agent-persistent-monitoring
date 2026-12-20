%RUNELLIPSEDEMO  Two agents on elliptical trajectories monitor eight targets: the ellipse parameters
%   [X Y a b phi] of both agents are optimised with the IPA gradient, step (1/l)^0.7 * 1e-4 * [1 1 1 1 5].
%   The cost and gradient come from the explicit-Euler time-stepped simulation (runEllipseEuler; the
%   gradient is not divided by T and includes the dependence of the phase on a and b).  The horizon is T = 300.
%
%   Run `setup` once first.  Optional variables before running: numIter (500), timeStep (0.1),
%   headless (false, skips figures and animation), animate (true), decentralized (false: an agent keeps
%   its derivative of R_i when R_i hits 0 unless it senses target i then), videoFile ('', or e.g.
%   'run.mp4' to record the animation; MATLAB only).

if ~exist('numIter', 'var'),       numIter       = 500;    end
if ~exist('timeStep', 'var'),      timeStep      = 0.1;    end
if ~exist('headless', 'var'),      headless      = false;  end
if ~exist('animate', 'var'),       animate       = true;   end
if ~exist('decentralized', 'var'), decentralized = false;  end
if ~exist('videoFile', 'var'),     videoFile     = '';     end

P = ellipseExampleProblem();
theta0 = ellipseExampleParameters();
schedule = struct('iter', numIter, 'step', 1e-4, 'alpha', 0.7, 'scale', [1 1 1 1 5], 'verbose', 10, ...
                  'decentralized', decentralized, 'timeStep', timeStep);
[theta, costHistory] = optimizeEllipses(P, theta0, schedule);
finalRun = runEllipseEuler(P, theta, struct('gradient', false, 'trace', ~headless, 'timeStep', timeStep));
costHistory(end+1) = finalRun.J;  % Include the last update.
fprintf('J: %.3f -> %.3f   (best %.3f)\n', costHistory(1), costHistory(end), min(costHistory));
for agent = 1:P.numAgents
    fprintf('agent %d [X Y a b phi]: %s\n', agent, mat2str(round(theta(agent, :) * 100) / 100));
end

if ~headless
    figure;
    subplot(2, 3, 1); plotEllipses(P, theta0, 'initial ellipses');
    subplot(2, 3, 2); plotEllipses(P, theta, 'optimised ellipses');
    subplot(2, 3, 3); plotEllipseUncertainty(P, finalRun);
    subplot(2, 1, 2); plot(0:numIter, costHistory, 'LineWidth', 2);
    xlabel('iteration');  ylabel('cost J');
    if animate, animateEllipses(P, theta, finalRun, 4, videoFile); end
end
