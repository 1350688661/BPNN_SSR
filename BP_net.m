% clear
% close all
% clc
seed_value = 546;     % 选择你喜欢的任意整数
rng(seed_value);     % 设置MATLAB全局随机种子
total_number = 0;
%% =========================== 数据处理 ===================================
load('./dataset/BP_train_input_jifen.mat');  % 变量名为Input
load('./dataset/BP_train_output_jifen.mat'); % 变量名为Output
% load('./dataset/combined_input_dataset.mat');  % 变量名为Input
% load('./dataset/combined_output_dataset.mat'); % 变量名为Output
% load('./dataset/train_input_dataset_0913.mat');
% load('./dataset/train_output_dataset_0913.mat');
load('./dataset/BP_test_input_system.mat');  % 变量名为Input
load('./dataset/BP_test_output_system.mat'); % 变量名为Output


% data_x = input_combinedData;
% data_y = output_combinedData;  
data_x = train_input_data;
data_y = train_output_data;   
test_x = test_input_data;
test_y = test_output_data; 


num_samples = size(data_x, 1);
shuffled_indices = randperm(num_samples);
data_x = data_x(shuffled_indices, :);
data_y = data_y(shuffled_indices, :);


train_ratio = 1;
train_size = round(train_ratio * size(data_x, 1));
X_train = data_x(1:train_size, [5,6,7,2])';
Y_train = data_y(1:train_size, 2)';

test_size = round(1 * size(test_x, 1));
X_test = test_x(1 : test_size, :)';
Y_test = test_y(1 : test_size, :)';
%% ========================================================================

%% ============================ 神经网络 ==================================
ttime = 0;
while 1
    ttime = ttime + 1;
    seed_value = seed_value + 1;
    % ============================== 训练 =================================
    % 构建BP神经网络 - 修改为三个隐藏层
    rng(seed_value);
    % 定义三个隐藏层的神经元数量，可以根据需要调整
    % hiddenLayerSizes = [10, 8, 4]; % 例如：第一层10个神经元，第二层8个，第三层4个
    % net = newff(X_train, Y_train, hiddenLayerSizes, {'tansig', 'tansig', 'tansig', 'purelin'});
    net = newff(X_train, Y_train, 4, {'tansig', 'purelin'});

    net.inputs{1}.processFcns = {};			% 不对输入层数据进行归一化
    net.outputs{2}.processFcns = {};		% 不对输出层数据进行归一化


    net.trainParam.epochs = 5000;
    net.trainParam.goal = 1e-13;
    net.trainParam.lr = 0.01;
    net.performFcn = 'mse';
    net.trainFcn = 'trainlm'
    net.trainparam.max_fail =200
    net.trainParam.show = NaN;     % 不显示任何训练信息
    
    % 训练网络
    net = train(net, X_train, Y_train);
    % =====================================================================
    % ===============================测试==================================
    Y_pre = sim(net, X_train); %用训练好的模型进行仿真
    error = Y_pre - Y_train
    % -------------------------------------
    MSE1 = mean((error(1, :)).^2);
    MSE2 = mean((error(1, :)).^2);
    total_MSE = 0.5 * MSE1 + 0.5 * MSE2;
    fprintf('输出1 MSE: %.6f\n', MSE1);
    fprintf('输出2 MSE: %.6f\n', MSE2);
    fprintf('加权总MSE: %.6f\n', total_MSE);
    fprintf('seed: %d\n', seed_value);
    % -------------------------------------
    % double = mean(error);
    % RMSE_double_error = sqrt(mean(total_MSE - error).^2);
    % pr_double_MSE = RMSE_double_error;
    % disp(['sum(MSE)为:  ', num2str(pr_double_MSE)])
    % disp(['训练次数为:  ', num2str(ttime)])
    % =====================================================================


    figure(1)
    clf;
    % 第一个子图：期望值 y_test
    subplot(3, 1, 1) % 3行1列的第1个位置
    plot(Y_train(1, :), 'bo-')
    hold on
    plot(Y_pre(1, :), 'r*-')
    hold on
    title('id期望值')
    xlabel('数据组数')
    ylabel('id值')
    legend('期望值', 'Location', 'best') % 添加图例并自动选择位置

    subplot(3, 1, 2) % 3行1列的第2个位置
    plot(Y_train(1, :), 'bo-')
    hold on
    plot(Y_pre(1, :), 'r*-')
    hold on
    title('iq期望值')
    xlabel('数据组数')
    ylabel('iq值')
    legend('期望值', 'Location', 'best') % 添加图例并自动选择位置
    
    
    % 第三个子图：误差 double_error
    subplot(3, 1, 3) % 3行1列的第3个位置
    plot(error(1, :), 's', 'MarkerFaceColor', 'b', 'MarkerEdgeColor', 'b')
    title('误差')
    xlabel('数据组数')
    ylabel('误差值')
    legend('误差', 'Location', 'best')
    
    % 添加全局标题（可选）
    sgtitle('测试集预测值和期望值的误差对比') 

    drawnow;

    % gensim(net)
    

    if total_MSE <= 0.000002
        fileName = sprintf('tod_0912_%d_%d__idiq.mat', seed_value, total_number);  % 当seed是数值类型时
        save(fileName, 'net')
        % gensim(net)
        total_number = total_number + 1
        if total_number == 5
            break;
        end
    end

end