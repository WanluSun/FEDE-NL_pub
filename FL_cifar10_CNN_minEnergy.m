function FL_cifar10_CNN_minEnergy
% ==================== 主函数（联合优化 theta + tcomm） ====================

clear; clc;
rng(1);

%==================== 超参数 ====================
numUsers      = 9;
numRounds     = 50;
miniBatchSize = 64;
learnRate     = 1.2e-2;

theta0 = 1;   % 压缩率初值


%==================== 读取 CIFAR-10 数据 ====================
dataDir = 'cifar-10-batches-mat';
[XTrainAll, YTrainAll, XTestAll, YTestAll] = loadCIFAR10(dataDir);
numTrain = numel(YTrainAll);

%==================== 按用户划分 ====================
idxAll   = randperm(numTrain);
userIdx  = cell(numUsers,1);
startPos = 1;
for u = 1:numUsers
    if u < numUsers
        n_u = floor(numTrain/numUsers);
    else
        n_u = numTrain - startPos + 1;
    end
    userIdx{u} = idxAll(startPos:startPos+n_u-1);
    startPos   = startPos + n_u;
end

XTrainUsers = cell(numUsers,1);
YTrainUsers = cell(numUsers,1);
for u = 1:numUsers
    idx = userIdx{u};
    XTrainUsers{u} = XTrainAll(:,:,:,idx);
    YTrainUsers{u} = YTrainAll(idx);
end

% ==================== 初始化 CNN（未压缩） ====================
netGlobalFull = initGlobalNet();

%==================== 联合优化 [theta, tcomm] ====================
doEnergyOpt = true;

% 决策变量边界：theta in [0.1,1], tcomm in [5,9]
lb = [0.2, 5];
ub = [1.0, 9];

theta_init = theta0;
tcomm0     = 7;          % tcomm 默认初值
x0         = [theta_init, tcomm0]; 

% ---------- 加载 & 编译 Simulink ----------
mdl = 'FLEnergyModel_theta_tcomm_demo';

assignin('base','theta', theta0);
assignin('base','tcomm', 7);

load_system(mdl);
set_param(mdl,'SimulationCommand','update');

try
    set_param(mdl,'FastRestart','on');
catch
end

try
    set_param(mdl,'FastRestart','on');
catch
end

if doEnergyOpt
    fprintf('=== 阶段 1：粒子群全局优化 x=[theta,tcomm] ===\n');

    global PS_theta_hist PS_tcomm_hist PS_E_hist
    PS_theta_hist = [];
    PS_tcomm_hist = [];
    PS_E_hist     = [];

    energyFunPS = @(x) logEnergyFunPS_2var(x, numRounds, numUsers, userIdx, netGlobalFull);

    nvars = 2;

    optsPS = optimoptions('particleswarm', ...
        'Display','iter', ...
        'SwarmSize', 6, ...
        'MaxIterations', 3, ...
        'MaxStallIterations', 2, ...
        'FunctionTolerance', 1e-2, ...
        'PlotFcn', @pswplotbestf);

    [x_gbest, fval_gbest] = particleswarm(energyFunPS, nvars, lb, ub, optsPS);
    fprintf('  PSO结果：theta=%.4f, tcomm=%.4f, E≈%.3f\n', x_gbest(1), x_gbest(2), fval_gbest);

    fprintf('=== 阶段 2：fmincon (SQP) 局部精细化 ===\n');

    energyFun = @(x) FLEnergyModel_2var(x, numRounds, numUsers, userIdx, netGlobalFull);

    options = optimoptions('fmincon', ...
        'Display','iter', ...
        'Algorithm','sqp', ...
        'OutputFcn', @xPlotOutfun_2var, ...
        'PlotFcn', {@optimplotfval}, ...
        'MaxIterations', 40, ...
        'MaxFunctionEvaluations', 120, ...
        'OptimalityTolerance', 1e-2, ...
        'StepTolerance', 1e-3, ...
        'FunctionTolerance', 1e-3);

    x_init = x_gbest;
    xOpt   = fmincon(energyFun, x_init, [],[],[],[], lb, ub, [], options);

    thetaOpt = xOpt(1);
    tcommOpt = xOpt(2);
else
    thetaOpt = theta0;
    tcommOpt = tcomm0;
end

% 用最终最优解再跑一次能量模型，得到 n 和各用户能耗
[Etot_ref, nOpt, E_users_round] = FLEnergyModel(thetaOpt, tcommOpt, numRounds, numUsers, userIdx, netGlobalFull);

localEpochs = max(1, round(nOpt));
fprintf('>>> 最优解：theta=%.3f, tcomm=%.3f, local epoch n=%d\n', thetaOpt, tcommOpt, localEpochs);

% 汇总可视化：PSO采样点 + 最终解
visualizeXOptimization(lb, ub, [thetaOpt,tcommOpt], Etot_ref);          % 3D
visualizeXOptimizationHeatmap(lb, ub, [thetaOpt,tcommOpt], Etot_ref);  % 热力图
plotEnergyLandscapeWithLocalMinima(lb, ub, [thetaOpt,tcommOpt], Etot_ref);


%==================== 剪枝 ====================
netGlobal = compressCNN_structured(netGlobalFull, thetaOpt);

[theta_param_real, theta_nnz_real] = calcModelCompression(netGlobalFull, netGlobal);
fprintf('>>> 实际参数压缩率 theta_param = %.3f, 实际非零压缩率 theta_nnz = %.3f\n', ...
    theta_param_real, theta_nnz_real);

%==================== 能量约束初始化 ====================
E0_user      = 30e3;                        % 每个用户初始总能量（J）
E_user       = E0_user * ones(numUsers,1);  % 当前剩余能量（J）
onlineRounds = zeros(numUsers,1);

fprintf('>>> 单用户平均单轮能量 Etot_ref = %.3f kJ\n', Etot_ref/1e3);

E_user_round = E_users_round;

%==================== 联邦训练 ====================
roundIdx = 0;

while any(E_user > 0)
    roundIdx = roundIdx + 1;
    fprintf('===== Round %d =====\n', roundIdx);

    netsLocal = cell(numUsers,1);

    activeUsers = find(E_user > 0);
    fprintf('  当前在线用户: '); fprintf('%d ', activeUsers); fprintf('\n');

    for k = 1:numel(activeUsers)
        u = activeUsers(k);
        fprintf('  User %d training... (E_remain = %.2f kJ)\n', u, E_user(u)/1e3);

        netLocal = netGlobal;
        netLocal = localUpdate(netLocal, XTrainUsers{u}, YTrainUsers{u}, localEpochs, miniBatchSize, learnRate);
        netsLocal{u} = netLocal;

        E_user(u)       = E_user(u) - E_user_round(u);
        onlineRounds(u) = onlineRounds(u) + 1;

        if E_user(u) <= 0
            fprintf('    User %d 能量耗尽，本轮后掉线。\n', u);
        end
    end

    if all(cellfun(@isempty, netsLocal))
        fprintf('  本轮无可用用户，训练结束。\n');
        break;
    end

    netGlobal = fedAvg(netGlobal, netsLocal, userIdx);

    acc = evaluateAccuracy(netGlobal, XTestAll, YTestAll, miniBatchSize);
    fprintf('  ==> Test accuracy: %.2f%%\n', acc*100);
end

fprintf('===== 每个用户的在线轮数（在线时间） =====\n');
for u = 1:numUsers
    fprintf('User %d: %d rounds, 剩余能量 = %.2f kJ\n', u, onlineRounds(u), max(E_user(u),0)/1e3);
end

try
    set_param(mdl,'FastRestart','off');
catch
end

end % 主函数结束


% =============== 子函数 1：构建完整 CNN =====================
function net = initGlobalNet()
layers = [
    imageInputLayer([32 32 3],"Normalization","none","Name","input")

    convolution2dLayer(3,64,"Padding","same","Name","conv1")
    batchNormalizationLayer("Name","bn1")
    reluLayer("Name","relu1")
    maxPooling2dLayer(2,"Stride",2,"Name","pool1")

    convolution2dLayer(3,128,"Padding","same","Name","conv2")
    batchNormalizationLayer("Name","bn2")
    reluLayer("Name","relu2")
    maxPooling2dLayer(2,"Stride",2,"Name","pool2")

    fullyConnectedLayer(512,"Name","fc1")
    reluLayer("Name","relu3")
    dropoutLayer(0.5,"Name","drop1")

    fullyConnectedLayer(10,"Name","fc2")
    softmaxLayer("Name","softmax")
    ];
net = dlnetwork(layerGraph(layers));
end


% =============== 子函数 2：本地训练 ===================
function net = localUpdate(net, X, Y, numEpochs, miniBatchSize, learnRate)
beta   = 0.9;
numObs = numel(Y);

learnables = net.Learnables;
v = learnables;
for p = 1:size(v,1)
    v.Value{p} = zeros(size(v.Value{p}), 'like', v.Value{p});
end

fullE = floor(numEpochs);
frac  = numEpochs - fullE;
doPartial = frac > 1e-12;
numLoops = fullE + double(doPartial);

for loop = 1:numLoops
    idx = randperm(numObs);

    if loop <= fullE
        numUse = numObs;
        epTag  = loop;
        epType = "Full";
    else
        numUse = max(1, ceil(frac * numObs));
        epTag  = fullE + frac;
        epType = "Partial";
    end

    idxUse = idx(1:numUse);

    totalLoss  = 0;
    numBatches = 0;

    for i = 1:miniBatchSize:numUse
        batchIdx = idxUse(i:min(i+miniBatchSize-1, numUse));

        Xb = X(:,:,:,batchIdx);
        Yb = Y(batchIdx);

        dlX = dlarray(single(Xb),"SSCB");
        T   = onehotencode(Yb, 2)';   % 10 x N
        dlT = dlarray(single(T));

        [grads, state, loss] = dlfeval(@modelGradients, net, dlX, dlT);
        net.State = state;

        totalLoss  = totalLoss + double(extractdata(loss));
        numBatches = numBatches + 1;

        learnables = net.Learnables;
        for p = 1:size(learnables,1)
            g          = grads.Value{p};
            v.Value{p} = beta * v.Value{p} + (1 - beta) * g;
            learnables.Value{p} = learnables.Value{p} - learnRate * v.Value{p};
        end
        net.Learnables = learnables;
    end

    fprintf('      Local Epoch (%s) %.3f, Used %d/%d samples, Avg Loss = %.4f\n', ...
        epType, double(epTag), numUse, numObs, totalLoss/max(1,numBatches));
end
end


% =============== 子函数 3：计算梯度 ==========================
function [gradients, state, loss] = modelGradients(net, dlX, dlT)
[dlY, state] = forward(net, dlX);
loss      = crossentropy(dlY, dlT, 'TargetCategories','independent');
gradients = dlgradient(loss, net.Learnables);
end


% =============== 子函数 4：FedAvg 聚合 =======================
function netGlobal = fedAvg(netGlobal, netsLocal, userIdx)
active    = find(~cellfun(@isempty, netsLocal));
numActive = numel(active);
if numActive == 0
    warning('fedAvg: 当前轮无可用的本地模型，返回原全局模型。');
    return;
end

nUser = zeros(numActive,1);
for i = 1:numActive
    u = active(i);
    nUser(i) = numel(userIdx{u});
end
wUser = nUser / sum(nUser);

Lg = netGlobal.Learnables;
for p = 1:size(Lg,1)
    v = zeros(size(Lg.Value{p}), 'like', Lg.Value{p});
    for i = 1:numActive
        u = active(i);
        Ll = netsLocal{u}.Learnables;
        v  = v + wUser(i) * Ll.Value{p};
    end
    Lg.Value{p} = v;
end
netGlobal.Learnables = Lg;
end


% =============== 子函数 5：读取 CIFAR-10 数据集 ==============
function [XTrainAll, YTrainAll, XTestAll, YTestAll] = loadCIFAR10(dataDir)
numTrainBatches = 5;
numPerBatch     = 10000;
numTrain        = numTrainBatches * numPerBatch;

XTrainAll = zeros(32,32,3,numTrain,'single');
YTrain    = zeros(numTrain,1,'uint8');

idxStart = 1;
for b = 1:numTrainBatches
    batchFile = fullfile(dataDir, sprintf('data_batch_%d.mat', b));
    S         = load(batchFile);

    data = reshape(S.data', 32,32,3,[]);
    data = permute(data, [2 1 3 4]);

    idxEnd = idxStart + numPerBatch - 1;
    XTrainAll(:,:,:,idxStart:idxEnd) = single(data) / 255.0;
    YTrain(idxStart:idxEnd) = uint8(S.labels(:));

    idxStart = idxEnd + 1;
end

YTrainAll = categorical(YTrain);

S = load(fullfile(dataDir, 'test_batch.mat'));
data = reshape(S.data',32,32,3,[]);
data = permute(data, [2 1 3 4]);
XTestAll = single(data) / 255.0;
YTestAll = categorical(uint8(S.labels(:)));
end


% =============== 子函数 6：测试精度 ==========================
function acc = evaluateAccuracy(net, X, Y, miniBatchSize)
numObs     = numel(Y);
numCorrect = 0;

for i = 1:miniBatchSize:numObs
    batchIdx = i:min(i+miniBatchSize-1, numObs);

    Xb = X(:,:,:,batchIdx);
    Yb = Y(batchIdx);

    dlX = dlarray(single(Xb),"SSCB");
    dlY = forward(net, dlX);

    [~, idxMax] = max(extractdata(dlY), [], 1);
    predDigits  = (idxMax - 1)';
    Ypred       = categorical(predDigits);

    numCorrect = numCorrect + sum(Ypred == Yb);
end

acc = numCorrect / numObs;
end


% =============== 子函数 7：剪枝 ====================
function netPruned = compressCNN_structured(netFull, theta)
theta = max(0.05, min(1, theta));
alpha = sqrt(theta);

L = netFull.Learnables;

% conv1
idx_c1_W = find(L.Layer=="conv1" & L.Parameter=="Weights");
idx_c1_b = find(L.Layer=="conv1" & L.Parameter=="Bias");
W1_full  = extractdata(L.Value{idx_c1_W});
b1_full  = extractdata(L.Value{idx_c1_b});

F1 = size(W1_full,4);
K1 = max(1, round(F1 * alpha));

score1 = squeeze(sum(sum(sum(abs(W1_full),1),2),3));
[~, idxSort1] = sort(score1, 'descend');
idxKeep1 = idxSort1(1:K1);

W1_new = W1_full(:,:,:,idxKeep1);
b1_new = b1_full(:,:,idxKeep1);

% conv2
idx_c2_W = find(L.Layer=="conv2" & L.Parameter=="Weights");
idx_c2_b = find(L.Layer=="conv2" & L.Parameter=="Bias");
W2_full  = extractdata(L.Value{idx_c2_W});
b2_full  = extractdata(L.Value{idx_c2_b});

F2 = size(W2_full,4);
K2 = max(1, round(F2 * alpha));

score2 = squeeze(sum(sum(sum(abs(W2_full),1),2),3));
[~, idxSort2] = sort(score2, 'descend');
idxKeep2 = idxSort2(1:K2);

W2_new = W2_full(:,:,idxKeep1, idxKeep2);
b2_new = b2_full(:,:,idxKeep2);

% fc1
idx_f1_W = find(L.Layer=="fc1" & L.Parameter=="Weights");
idx_f1_b = find(L.Layer=="fc1" & L.Parameter=="Bias");
Wf1_full = extractdata(L.Value{idx_f1_W});
bf1_full = extractdata(L.Value{idx_f1_b});

F2_conv = size(W2_full,4);
D       = size(Wf1_full,2);
spatial = round(sqrt(D / F2_conv));

Wf1_4d     = reshape(Wf1_full, [512, spatial, spatial, F2_conv]);
Wf1_new_4d = Wf1_4d(:,:,:,idxKeep2);
Wf1_new    = reshape(Wf1_new_4d, [512, spatial*spatial*K2]);
bf1_new    = bf1_full;

% fc2
idx_f2_W = find(L.Layer=="fc2" & L.Parameter=="Weights");
idx_f2_b = find(L.Layer=="fc2" & L.Parameter=="Bias");
Wf2_new  = extractdata(L.Value{idx_f2_W});
bf2_new  = extractdata(L.Value{idx_f2_b});

layersNew = [
    imageInputLayer([32 32 3],"Normalization","none","Name","input")

    convolution2dLayer(3, K1,"Padding","same","Name","conv1")
    batchNormalizationLayer("Name","bn1")
    reluLayer("Name","relu1")
    maxPooling2dLayer(2,"Stride",2,"Name","pool1")

    convolution2dLayer(3, K2,"Padding","same","Name","conv2")
    batchNormalizationLayer("Name","bn2")
    reluLayer("Name","relu2")
    maxPooling2dLayer(2,"Stride",2,"Name","pool2")

    fullyConnectedLayer(512,"Name","fc1")
    reluLayer("Name","relu3")
    dropoutLayer(0.5,"Name","drop1")

    fullyConnectedLayer(10,"Name","fc2")
    softmaxLayer("Name","softmax")
    ];

netPruned = dlnetwork(layerGraph(layersNew));
Lnew = netPruned.Learnables;

idx = find(Lnew.Layer=="conv1" & Lnew.Parameter=="Weights"); Lnew.Value{idx} = dlarray(single(W1_new));
idx = find(Lnew.Layer=="conv1" & Lnew.Parameter=="Bias");    Lnew.Value{idx} = dlarray(single(b1_new));

idx = find(Lnew.Layer=="conv2" & Lnew.Parameter=="Weights"); Lnew.Value{idx} = dlarray(single(W2_new));
idx = find(Lnew.Layer=="conv2" & Lnew.Parameter=="Bias");    Lnew.Value{idx} = dlarray(single(b2_new));

idx = find(Lnew.Layer=="fc1" & Lnew.Parameter=="Weights");   Lnew.Value{idx} = dlarray(single(Wf1_new));
idx = find(Lnew.Layer=="fc1" & Lnew.Parameter=="Bias");      Lnew.Value{idx} = dlarray(single(bf1_new));

idx = find(Lnew.Layer=="fc2" & Lnew.Parameter=="Weights");   Lnew.Value{idx} = dlarray(single(Wf2_new));
idx = find(Lnew.Layer=="fc2" & Lnew.Parameter=="Bias");      Lnew.Value{idx} = dlarray(single(bf2_new));

netPruned.Learnables = Lnew;

fprintf('Structured pruning: theta=%.3f, K1=%d, K2=%d\n', theta, K1, K2);
end


% =============== 子函数 8：计算参考量 ===============
function [theta_param, theta_nnz] = calcModelCompression(netFull, netComp)
L_full = netFull.Learnables;
L_comp = netComp.Learnables;

P_full = 0;
for i = 1:size(L_full,1)
    W = gather(extractdata(L_full.Value{i}));
    P_full = P_full + numel(W);
end

P_comp = 0;
P_comp_nnz = 0;
for i = 1:size(L_comp,1)
    Wc = gather(extractdata(L_comp.Value{i}));
    P_comp     = P_comp + numel(Wc);
    P_comp_nnz = P_comp_nnz + nnz(Wc);
end

theta_param = P_comp / P_full;
theta_nnz   = P_comp_nnz / P_full;
end


% =============== 子函数 9：能量模型（Simulink 联合仿真） =====
function [E, nVal, E_users] = FLEnergyModel(theta, tcomm, numRounds, numUsers, userIdx, netTemplate) %#ok<INUSD>
theta = max(0.05, min(1.0, theta));
tcomm = max(5.0,  min(9.0, tcomm)); 

mdl = 'FLEnergyModel_theta_tcomm_demo';

if ~bdIsLoaded(mdl)
    load_system(mdl);
    set_param(mdl,'SimulationCommand','update');
end
assignin('base','theta', theta);
assignin('base','tcomm', tcomm);
simIn = Simulink.SimulationInput(mdl);
simIn = simIn.setVariable('theta', theta);
simIn = simIn.setVariable('tcomm', tcomm);

try
    simIn = simIn.setModelParameter('FastRestart','on');
catch
end

t0 = tic;
simOut = sim(simIn);
tsim = toc(t0);
if tsim > 1.5
    fprintf('[sim slow] theta=%.4f, tcomm=%.4f, time=%.2fs\n', theta, tcomm, tsim);
end

if isprop(simOut, 'Ei_total')
    E_data = simOut.Ei_total;
    if isstruct(E_data) && isfield(E_data,'signals')
        E = E_data.signals.values(end);
    elseif isa(E_data,'timeseries')
        E = E_data.Data(end);
    else
        E = E_data(end);
    end
else
    error('Simulink 中找不到信号 Ei_total，请检查模型输出名称。');
end

E_users = zeros(numUsers,1);
for u = 1:numUsers
    sigName = sprintf('Ei_total_%d', u);
    if isprop(simOut, sigName)
        Eu_data = simOut.(sigName);
        if isstruct(Eu_data) && isfield(Eu_data,'signals')
            E_users(u) = Eu_data.signals.values(end);
        elseif isa(Eu_data,'timeseries')
            E_users(u) = Eu_data.Data(end);
        else
            E_users(u) = Eu_data(end);
        end
    else
        error('Simulink 中找不到信号 %s，请检查模型输出名称。', sigName);
    end
end

if isprop(simOut, 'n')
    n_data = simOut.n;
    if isstruct(n_data) && isfield(n_data,'signals')
        nVal = n_data.signals.values(end);
    elseif isa(n_data,'timeseries')
        nVal = n_data.Data(end);
    else
        nVal = n_data(end);
    end
else
    nVal = 1;
    warning('Simulink 输出中没有 n，使用默认值 n=1');
end

E       = double(E);
nVal    = double(nVal);
E_users = double(E_users);
end


% =============== 子函数 10：SQP 输出函数（打印轨迹） ==========
function stop = xPlotOutfun_2var(x, optimValues, state)
stop = false;
if strcmp(state,'iter')
    fprintf('    [SQP] iter=%d, theta=%.4f, tcomm=%.4f, f=%.4f\n', ...
        optimValues.iteration, x(1), x(2), optimValues.fval);
end
end


% =============== 子函数 11：粒子群目标函数（二维） ============
function E = logEnergyFunPS_2var(x, numRounds, numUsers, userIdx, netTemplate)
theta = x(1);
tcomm = x(2);

[E, ~, ~] = FLEnergyModel(theta, tcomm, numRounds, numUsers, userIdx, netTemplate);

global PS_theta_hist PS_tcomm_hist PS_E_hist
PS_theta_hist(end+1,1) = theta;
PS_tcomm_hist(end+1,1) = tcomm;
PS_E_hist(end+1,1)     = E;
end


% =============== 子函数 12：目标函数封装（二维） =============
function E = FLEnergyModel_2var(x, numRounds, numUsers, userIdx, netTemplate)
theta = x(1);
tcomm = x(2);
[E, ~, ~] = FLEnergyModel(theta, tcomm, numRounds, numUsers, userIdx, netTemplate);
end


% =============== 子函数 13：可视化 ==========
function visualizeXOptimization(lb, ub, xOpt, Etot_ref)
global PS_theta_hist PS_tcomm_hist PS_E_hist

% -------- 数据检查 --------
if isempty(PS_theta_hist) || isempty(PS_tcomm_hist) || isempty(PS_E_hist)
    warning('PSO 采样历史为空，无法绘图。');
    return;
end

theta_true = sqrt(max(PS_theta_hist(:), 0));    % 防止数值误差导致负数
tcomm      = PS_tcomm_hist(:);
E          = PS_E_hist(:);

thetaOpt_true = sqrt(max(xOpt(1), 0));
tcommOpt      = xOpt(2);

lb_true = [sqrt(lb(1)), lb(2)];
ub_true = [sqrt(ub(1)), ub(2)];

figure('Name','3D Energy Landscape (theta_true, tcomm, E)','NumberTitle','off');
scatter3(theta_true, tcomm, E, 40, E, 'filled');
grid on; box on;
xlabel('\theta_{\rm true}=\surd\theta_{\rm code}');
ylabel('t_{comm}');
zlabel('Energy E');
title('Energy Landscape: PSO samples + SQP optimum (theta corrected)');
colorbar;
view(45, 25);

xlim([lb_true(1), ub_true(1)]);
ylim([lb_true(2), ub_true(2)]);

% -------- 标出最优点 --------
hold on;
plot3(thetaOpt_true, tcommOpt, Etot_ref, 'rp', 'MarkerSize', 14, 'MarkerFaceColor','r');
text(thetaOpt_true, tcommOpt, Etot_ref, ...
    sprintf('  Opt(%.3f, %.3f)', thetaOpt_true, tcommOpt), 'FontWeight','bold');


plot3([thetaOpt_true thetaOpt_true], [tcommOpt tcommOpt], [min(E) Etot_ref], 'r--', 'LineWidth', 1);
hold off;
end


function visualizeXOptimizationHeatmap(lb, ub, xOpt, Etot_ref)
global PS_theta_hist PS_tcomm_hist PS_E_hist

if isempty(PS_theta_hist) || isempty(PS_tcomm_hist) || isempty(PS_E_hist)
    warning('PSO 采样历史为空，无法绘图。');
    return;
end

theta_true = sqrt(max(PS_theta_hist(:), 0));
tcomm      = PS_tcomm_hist(:);
E          = PS_E_hist(:);

thetaOpt_true = sqrt(max(xOpt(1), 0));
tcommOpt      = xOpt(2);

lb_true = [sqrt(lb(1)), lb(2)];
ub_true = [sqrt(ub(1)), ub(2)];

figure('Name','Energy Heatmap (theta_true,tcomm)','NumberTitle','off');
scatter(theta_true, tcomm, 55, E, 'filled');
grid on; box on;
xlabel('\theta_{\rm true}=\surd\theta_{\rm code}');
ylabel('t_{comm}');
title('Energy Heatmap: color = E (theta corrected)');
colorbar;

xlim([lb_true(1), ub_true(1)]);
ylim([lb_true(2), ub_true(2)]);

hold on;
plot(thetaOpt_true, tcommOpt, 'rp', 'MarkerSize', 14, 'MarkerFaceColor','r');
text(thetaOpt_true, tcommOpt, sprintf('  Opt E=%.3f', Etot_ref), 'FontWeight','bold');
hold off;
end


function plotEnergyLandscapeWithLocalMinima(lb, ub, xOpt, Etot_ref)
global PS_theta_hist PS_tcomm_hist PS_E_hist

if isempty(PS_theta_hist) || isempty(PS_tcomm_hist) || isempty(PS_E_hist)
    warning('PSO 采样历史为空，无法绘图。');
    return;
end

theta_true = sqrt(max(PS_theta_hist(:), 0));
tcomm      = PS_tcomm_hist(:);
E          = PS_E_hist(:);

thetaOpt_true = sqrt(max(xOpt(1), 0));
tcommOpt      = xOpt(2);

if numel(E) < 15
    warning('采样点太少（%d个），很难可靠展示多局部最优。建议增大PSO采样点。', numel(E));
end

end

