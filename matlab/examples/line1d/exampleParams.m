function P = exampleParams()
%EXAMPLEPARAMS  Default 1-D problem: 8 equally spaced targets on [0, 45].
%
%   Fields of the returned struct (see ipaGradient):
%     L, T, r, B        mission length, horizon, sensing range, max sensing rate
%     tar               target positions (integers)
%     A, R0             1 x (L+1) growth rate / initial uncertainty at each integer
%                       position (non-zero only at targets)

P.L = 45;  P.T = 300;
P.r = 3;   P.B = 5;
P.tar = 5:5:40;
P.A  = zeros(1, P.L + 1);   P.A(P.tar + 1)  = 0.8;
P.R0 = zeros(1, P.L + 1);   P.R0(P.tar + 1) = 1;
end
