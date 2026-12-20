%RUNDECENTRALIZEDDEMO  Centralised vs event-driven decentralised IPA, 2 agents.
%
%   Compares, on the same problem and initial trajectories,
%     'centralized'                   every agent uses global information
%     'decentralized'                 "almost decentralized" scheme of Thm 1
%                                     (local events + non-local depletion events)
%     'decentralized, ignore resets'  fully local: non-local events ignored
%   (Zhou, Cassandras, Yu, Andersson, "The price of decentralization").
%   Theorem 1 says the first two coincide.  The agents sweep overlapping target
%   ranges (5..25 and 15..30), so the third variant differs.  Run `setup` first.
%   Optional workspace variables: numIter, T, headless (skip the animation of the three
%   results), animate (default true), videoFile (record it, MATLAB only).

addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))));
setup;
if ~exist('numIter',  'var'), numIter  = 50;   end
if ~exist('animate', 'var'), animate = true; end
if ~exist('headless', 'var'), headless = false;  end
if ~exist('videoFile', 'var'), videoFile = '';   end

P = exampleParams();
P.tar = 5:5:30;  P.A(:) = 0;  P.R0(:) = 0;
P.A(P.tar+1) = 0.5;  P.R0(P.tar+1) = 1;
P.r = 3;
if exist('T', 'var'), P.T = T; end

maxSwitch = 300;
theta = zeros(2, maxSwitch);  W = zeros(2, maxSwitch);   % 2 agents (don't reuse a previous demo's variables)
[theta(1,:), W(1,:)] = initTrajectory(5, 25, 0.5, maxSwitch, 'sweep', P.tar);
[theta(2,:), W(2,:)] = initTrajectory(15, 30, 0.5, maxSwitch, 'sweep', P.tar);
s0 = [0, 35];  u0 = [1, -1];

variants = {struct('mode', 'centralized'), ...
            struct('mode', 'decentralized'), ...
            struct('mode', 'decentralized', 'communicateReset', false)};
names = {'centralized', 'decentralized', 'decentralized, ignore resets'};
costHistory = zeros(numel(variants), numIter + 1);
for v = 1:numel(variants)
    o = struct('iter', numIter, 'ipa', variants{v}, 'bounds', [5 30], 'alphaDecay', 0.7, 'stepW', 0.1, 'minW', 0);
    [thV, WV, history] = optimizeTrajectories(theta, W, P, s0, u0, o);
    [~, ~, finalCost] = ipaGradient(thV, WV, P, s0, u0, variants{v});
    costHistory(v,:) = [history, finalCost];
    runs{v} = struct('name', names{v}, 'theta', thV, 'W', WV, 's0', s0);
    fprintf('%-30s final J = %.4f\n', names{v}, costHistory(v,end));
end
if ~headless && animate
    animateLine(P, runs, 0.02, 25, videoFile);    % the three results one above the other
end
