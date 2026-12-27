#include "Eigen/Dense"
#include "ReadTSV.hpp"
#include "Utility.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <cmath>

ReadTSV::ReadTSV(std::string filepath, bool rn, bool cn) : hasRownames(rn), hasColnames(cn), readingString(false){
    Utility::Table::Raw t = Utility::Table::read(filepath, '\t', rn, cn);
    colnames = t.colnames;
    rownames = t.rownames;
    lineNumbers = t.lines;
    doubleData = Utility::Table::toNumbers(t, filepath, rn);
}

ReadTSV::ReadTSV(std::string filepath, bool rn, bool cn, bool string) : hasRownames(rn), hasColnames(cn), readingString(true){
    Utility::Table::Raw t = Utility::Table::read(filepath, '\t', rn, cn);
    colnames = t.colnames;
    rownames = t.rownames;
    stringData = t.cells;
}

Eigen::MatrixXd ReadTSV::getEigenMat(void){
    Eigen::MatrixXd scratch = Eigen::MatrixXd::Zero(doubleData.size(), doubleData[0].size());
    for(int i = 0; i < doubleData.size(); i++){
        for(int j = 0; j < doubleData[0].size(); j++){
            scratch(i, j) = doubleData[i][j];
        } 
    }
    return scratch;
}

void ReadTSV::print(void){
    if(hasColnames == true){
        for(int i = 0; i < colnames.size(); i++)
            std::cout << colnames[i] << "\t";
        std::cout << std::endl;
    }
    
    if(readingString == false){
        for(int i = 0; i < doubleData.size(); i++){
            if(hasRownames ==true)
                std::cout << rownames[i] << "\t";
            for(int j = 0; j < doubleData[0].size(); j++){
                std::cout << doubleData[i][j] << "\t";
            }
            std::cout << std::endl;
        }
    }else{
        for(int i = 0; i < stringData.size(); i++){
            if(hasRownames ==true)
                std::cout << rownames[i] << "\t";
            for(int j = 0; j < stringData[0].size(); j++){
                std::cout << stringData[i][j] << "\t";
            }
            std::cout << std::endl;
        }
    }
        
}
